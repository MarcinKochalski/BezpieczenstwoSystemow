"""
Skrypt treningowy dla SteganoGAN (DenseEncoder + DenseDecoder + BasicCritic WGAN)
dostosowany do datasetow w data/datasets/.

Uzycie (w srodowisku conda pytorchCuda):
    python train_steganogan.py --epochs 30 --steps-per-epoch 250 --batch-size 16

Wyjscia:
  - models/steganogan_d1.pt                  (najlepsze wagi Enkodera i Dekodera)
  - results/charts/steganogan_training.png   (wykres BER i PSNR w trakcie epok)
"""

from __future__ import annotations

import argparse
import io
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset

from stego_ml.ecc_codec import decode_bits_to_exe, encode_exe_to_bits
from stego_ml.models import (
    BasicCritic,
    DenseDecoder,
    DenseEncoder,
    decode_image_tiled,
    encode_image_tiled,
    quantize_8bit_ste,
    rgb_uint8_to_tensor,
    tensor_to_rgb_uint8,
)


def _make_synthetic_patch(patch_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generuje losowy syntetyczny kafelek (flat UI, gradient, szachownica lub szum),
    dzieki czemu siec dobrze generalizuje rowniez na flat_graphic i high_res.
    """
    kind = int(rng.integers(0, 4))
    h = w = patch_size

    if kind == 0:
        # Plaskie kolory + proste ksztalty (jak screenshot / flat_graphic)
        bg = tuple(int(v) for v in rng.integers(0, 256, size=3))
        img = Image.new("RGB", (w, h), color=bg)
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(2, 6))):
            x0, x1 = sorted(int(v) for v in rng.integers(0, w, size=2))
            y0, y1 = sorted(int(v) for v in rng.integers(0, h, size=2))
            color = tuple(int(v) for v in rng.integers(0, 256, size=3))
            if rng.random() < 0.5:
                draw.rectangle([x0, y0, x1, y1], fill=color)
            else:
                draw.ellipse([x0, y0, x1, y1], fill=color)
        return np.array(img, dtype=np.uint8)

    if kind == 1:
        # Szachownica o losowym rozmiarze kafelka i kolorach (w tym skrajne 0/255)
        tile = int(rng.integers(8, 48))
        if rng.random() < 0.5:
            palette = np.array([0, 128, 255], dtype=np.uint8)
            c1 = rng.choice(palette, size=3)
            c2 = rng.choice(palette, size=3)
        else:
            c1 = rng.integers(0, 256, size=3, dtype=np.uint8)
            c2 = rng.integers(0, 256, size=3, dtype=np.uint8)
        ox, oy = int(rng.integers(0, tile)), int(rng.integers(0, tile))
        xv, yv = np.meshgrid((np.arange(w) + ox) // tile, (np.arange(h) + oy) // tile)
        mask = ((xv + yv) % 2)[..., None]
        return np.where(mask == 0, c1, c2).astype(np.uint8)

    if kind == 2:
        # Plynny gradient + szum sensora (wysoka entropia, czesto nasycony przy 0/255)
        x = np.linspace(0, 1, w)
        y = np.linspace(0, 1, h)
        xv, yv = np.meshgrid(x, y)
        freqs = rng.uniform(1.0, 8.0, size=3)
        phases = rng.uniform(0.0, 2 * math.pi, size=3)
        grad = np.stack(
            [
                np.sin(xv * freqs[0] + phases[0]) * 0.5 + 0.5,
                np.cos(yv * freqs[1] + phases[1]) * 0.5 + 0.5,
                np.sin((xv + yv) * freqs[2] + phases[2]) * 0.5 + 0.5,
            ],
            axis=-1,
        )
        noise = rng.normal(0.0, float(rng.uniform(0.02, 0.12)), size=(h, w, 3))
        return (np.clip(grad + noise, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Jednolity kolor (w tym nasycone 0/255 - trudny przypadek graniczny)
    if rng.random() < 0.5:
        color = rng.choice(np.array([0, 128, 255], dtype=np.uint8), size=(1, 1, 3))
    else:
        color = rng.integers(0, 256, size=(1, 1, 3), dtype=np.uint8)
    return np.broadcast_to(color, (h, w, 3)).copy()


def _load_random_crop(path: Path, patch_size: int, rng: np.random.Generator) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if w < patch_size or h < patch_size:
            scale = max(patch_size / w, patch_size / h)
            img = img.resize((int(math.ceil(w * scale)), int(math.ceil(h * scale))), Image.BILINEAR)
            w, h = img.size
        x0 = int(rng.integers(0, w - patch_size + 1))
        y0 = int(rng.integers(0, h - patch_size + 1))
        crop = img.crop((x0, y0, x0 + patch_size, y0 + patch_size))
        arr = np.array(crop, dtype=np.uint8)
    if rng.random() < 0.5:
        arr = np.ascontiguousarray(arr[:, ::-1, :])
    if rng.random() < 0.5:
        arr = np.ascontiguousarray(arr[::-1, :, :])
    return arr


class StegoTrainDataset(Dataset):
    """
    Losuje wycinki patch_size x patch_size w proporcji:
      - ~45% DIV2K_train_HR (czyste bezstratne PNG 2K)
      - ~35% COCO val2017 (roznorodne zdjecia naturalne)
      - ~20% syntetyczne kafelki (plaskie ksztalty, gradienty z szumem, szachownice 0/255)
    Dodatkowo dla 25% prawdziwych zdjec dodaje losowy szum sensora (high-ISO),
    aby siec dobrze radzila sobie zarowno z czystymi, jak i zaszumionymi obrazami.
    """

    def __init__(
        self,
        div2k_dir: Path,
        coco_dir: Path,
        patch_size: int = 128,
        samples_per_epoch: int = 4000,
        synthetic_prob: float = 0.20,
        sensor_noise_prob: float = 0.25,
    ) -> None:
        self.div2k_files = sorted(div2k_dir.glob("*.png")) if div2k_dir.exists() else []
        self.coco_files = sorted(coco_dir.glob("*.jpg")) if coco_dir.exists() else []
        if not self.div2k_files and not self.coco_files:
            raise FileNotFoundError(
                f"Nie znaleziono obrazow treningowych w {div2k_dir} ani {coco_dir}."
            )
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.synthetic_prob = synthetic_prob
        self.sensor_noise_prob = sensor_noise_prob

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> torch.Tensor:
        # Niezalezne ziarno per probka (bezpieczne w multi-worker DataLoaderze)
        rng = np.random.default_rng()
        r = rng.random()

        if r < self.synthetic_prob:
            arr = _make_synthetic_patch(self.patch_size, rng)
        elif self.div2k_files and (not self.coco_files or r < self.synthetic_prob + 0.45):
            path = self.div2k_files[int(rng.integers(0, len(self.div2k_files)))]
            arr = _load_random_crop(path, self.patch_size, rng)
            if rng.random() < self.sensor_noise_prob:
                sigma = float(rng.uniform(5.0, 28.0))
                arr = np.clip(arr.astype(np.float32) + rng.normal(0.0, sigma, arr.shape), 0, 255).astype(np.uint8)
        else:
            path = self.coco_files[int(rng.integers(0, len(self.coco_files)))]
            arr = _load_random_crop(path, self.patch_size, rng)
            if rng.random() < self.sensor_noise_prob:
                sigma = float(rng.uniform(5.0, 28.0))
                arr = np.clip(arr.astype(np.float32) + rng.normal(0.0, sigma, arr.shape), 0, 255).astype(np.uint8)

        tensor = torch.from_numpy(arr.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        return tensor


def load_val_crops(val_dir: Path, crop_size: int = 256, max_images: int = 100) -> list[np.ndarray]:
    """Wczytuje i cache'uje srodkowe wycinki z DIV2K_valid_HR dla szybkiej i powtarzalnej walidacji."""
    files = sorted(val_dir.glob("*.png"))[:max_images]
    if not files:
        raise FileNotFoundError(f"Brak obrazow walidacyjnych w {val_dir}.")
    crops = []
    for p in files:
        with Image.open(p) as img:
            img = img.convert("RGB")
            w, h = img.size
            x0 = max(0, (w - crop_size) // 2)
            y0 = max(0, (h - crop_size) // 2)
            crop = img.crop((x0, y0, x0 + crop_size, y0 + crop_size))
            crops.append(np.array(crop, dtype=np.uint8))
    return crops


@torch.no_grad()
def evaluate_validation(
    encoder: DenseEncoder,
    decoder: DenseDecoder,
    val_crops: list[np.ndarray],
    data_depth: int,
    device: torch.device,
) -> tuple[float, float, float]:
    """
    Ocenia model po PRAWDZIWEJ kwantyzacji do uint8 (identycznie jak zapis PNG).
    Zwraca: (val_ber, val_psnr_db, rs_bpp).
    """
    encoder.eval()
    decoder.eval()
    rng = np.random.default_rng(42)

    total_bits = 0
    wrong_bits = 0
    psnr_list = []

    for rgb in val_crops:
        h, w, _ = rgb.shape
        bits = rng.integers(0, 2, size=(data_depth, h, w), dtype=np.uint8)

        cover_t = rgb_uint8_to_tensor(rgb).to(device)
        bits_t = torch.from_numpy(bits.astype(np.float32)).unsqueeze(0).to(device)

        stego_t = encoder(cover_t, bits_t)
        stego_rgb = tensor_to_rgb_uint8(stego_t)

        # Prawdziwy round-trip przez uint8 -> tensor -> decoder
        stego_q_t = rgb_uint8_to_tensor(stego_rgb).to(device)
        logits = decoder(stego_q_t)
        pred_bits = (logits.squeeze(0) >= 0.0).to(torch.uint8).cpu().numpy()

        wrong_bits += int(np.sum(pred_bits != bits))
        total_bits += bits.size

        mse = float(np.mean((rgb.astype(np.float64) - stego_rgb.astype(np.float64)) ** 2))
        psnr = 100.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
        psnr_list.append(psnr)

    val_ber = wrong_bits / max(total_bits, 1)
    val_psnr = float(np.mean(psnr_list))
    rs_bpp = max(0.0, (1.0 - 2.0 * val_ber) * data_depth)
    return val_ber, val_psnr, rs_bpp


@torch.no_grad()
def sanity_check_project_images(
    encoder: DenseEncoder,
    decoder: DenseDecoder,
    data_depth: int,
    device: torch.device,
) -> None:
    """Szybki test end-to-end (PNG + Reed-Solomon + SHA-256) na photo_like.png i flat_graphic.png."""
    exe_path = Path("data/exe_samples/test_program.exe")
    if not exe_path.exists():
        return
    exe_bytes = exe_path.read_bytes()

    for img_name in ("photo_like.png", "flat_graphic.png", "high_res.png"):
        img_path = Path("data/images") / img_name
        if not img_path.exists():
            continue
        cover_rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        h, w, _ = cover_rgb.shape

        bits_1d = encode_exe_to_bits(exe_bytes, total_bits=data_depth * h * w)
        bits_map = bits_1d.reshape(data_depth, h, w)

        stego_rgb = encode_image_tiled(encoder, cover_rgb, bits_map, device)
        # Prawdziwy zapis i odczyt PNG w pamieci
        buf = io.BytesIO()
        Image.fromarray(stego_rgb, mode="RGB").save(buf, format="PNG")
        buf.seek(0)
        reloaded_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)

        pred_map = decode_image_tiled(decoder, reloaded_rgb, device)
        ber = float(np.mean(pred_map != bits_map))
        mse = float(np.mean((cover_rgb.astype(np.float64) - reloaded_rgb.astype(np.float64)) ** 2))
        psnr = 100.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)

        try:
            recovered = decode_bits_to_exe(pred_map.reshape(-1))
            ok = recovered == exe_bytes
        except ValueError:
            ok = False

        print(f"    [e2e {img_name:16s}] BER={ber*100:5.3f}% | PSNR={psnr:5.2f} dB | ECC+SHA256={'OK' if ok else 'FAIL'}", flush=True)


def save_training_chart(history: dict[str, list[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["val_ber"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(epochs, [b * 100.0 for b in history["val_ber"]], marker="o", linewidth=2)
    ax1.axhline(1.0, color="red", linestyle="--", alpha=0.6, label="1.0% BER (bezpieczny zapas RS)")
    ax1.set_title("Walidacyjny blad bitowy (BER) po kwantyzacji PNG")
    ax1.set_xlabel("Epoka")
    ax1.set_ylabel("BER (%)")
    ax1.set_ylim(bottom=0)
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["val_psnr"], marker="o", color="green", linewidth=2)
    ax2.set_title("Jakosc wizualna stego-obrazu (PSNR)")
    ax2.set_xlabel("Epoka")
    ax2.set_ylabel("PSNR (dB)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening SteganoGAN (Dense + WGAN Critic) dla projektu.")
    parser.add_argument("--data-depth", type=int, default=1, help="D - liczba bitow na piksel (domyslnie 1)")
    parser.add_argument("--hidden-size", type=int, default=32, help="Liczba kanalow ukrytych (domyslnie 32)")
    parser.add_argument("--patch-size", type=int, default=128, help="Rozmiar wycinka treningowego (domyslnie 128)")
    parser.add_argument("--batch-size", type=int, default=16, help="Rozmiar batcha (domyslnie 16, <1.5 GB VRAM)")
    parser.add_argument("--epochs", type=int, default=30, help="Liczba epok (domyslnie 30)")
    parser.add_argument("--steps-per-epoch", type=int, default=250, help="Liczba batchy na epoke (domyslnie 250)")
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Epoki bez Krytyka na rozruch (domyslnie 3)")
    parser.add_argument("--mse-weight", type=float, default=100.0, help="Waga straty MSE obrazu (domyslnie 100.0)")
    parser.add_argument("--critic-weight", type=float, default=0.05, help="Waga straty Krytyka WGAN (domyslnie 0.05)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate Enkodera/Dekodera (domyslnie 1e-3)")
    parser.add_argument("--num-workers", type=int, default=4, help="Liczba workerow DataLoadera (domyslnie 4)")
    parser.add_argument("--resume", type=Path, default=None, help="Opcjonalny checkpoint .pt do dotrenowania (fine-tuning)")
    parser.add_argument("--out", type=Path, default=Path("models/steganogan_d1.pt"), help="Sciezka zapisu wag")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urzadzenie: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_ds = StegoTrainDataset(
        div2k_dir=Path("data/datasets/DIV2K_train_HR"),
        coco_dir=Path("data/datasets/val2017"),
        patch_size=args.patch_size,
        samples_per_epoch=args.steps_per_epoch * args.batch_size,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,  # probki sa juz losowane w __getitem__
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    print("Wczytuje wycinki walidacyjne z data/datasets/DIV2K_valid_HR...")
    val_crops = load_val_crops(Path("data/datasets/DIV2K_valid_HR"), crop_size=256, max_images=100)
    print(f"Train: {len(train_ds.div2k_files)} DIV2K + {len(train_ds.coco_files)} COCO + 20% synth + 25% noise | Val: {len(val_crops)} DIV2K")

    encoder = DenseEncoder(data_depth=args.data_depth, hidden_size=args.hidden_size).to(device)
    decoder = DenseDecoder(data_depth=args.data_depth, hidden_size=args.hidden_size).to(device)
    critic = BasicCritic(hidden_size=args.hidden_size).to(device)

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        encoder.load_state_dict(ckpt["encoder_state"])
        decoder.load_state_dict(ckpt["decoder_state"])
        print(f"Wczytano wagi startowe z {args.resume} (val_BER={ckpt.get('val_ber', 0)*100:.3f}%, val_PSNR={ckpt.get('val_psnr', 0):.2f} dB)")

    opt_ed = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=args.lr,
    )
    scheduler_ed = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ed, T_max=args.epochs, eta_min=1e-4)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=1e-4)

    bce_fn = nn.BCEWithLogitsLoss()
    mse_fn = nn.MSELoss()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    history: dict[str, list[float]] = {"val_ber": [], "val_psnr": [], "rs_bpp": []}

    best_score = -1e9
    best_ber_fallback = 1.0
    found_low_ber = False

    start_all = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        encoder.train()
        decoder.train()
        critic.train()

        use_critic = epoch > args.warmup_epochs
        sum_bce = 0.0
        sum_mse = 0.0
        sum_cgap = 0.0
        n_batches = 0

        for cover in train_loader:
            cover = cover.to(device, non_blocking=True)
            b, _, h, w = cover.shape
            bits = torch.randint(0, 2, (b, args.data_depth, h, w), device=device, dtype=torch.float32)

            # --- Faza 1: krok Krytyka WGAN (po zakonczeniu warm-up) ---
            if use_critic:
                for p in critic.parameters():
                    p.requires_grad_(True)
                with torch.no_grad():
                    stego_det = quantize_8bit_ste(encoder(cover, bits))

                score_real = critic(cover).mean()
                score_fake = critic(stego_det).mean()
                loss_critic = score_fake - score_real

                opt_critic.zero_grad(set_to_none=True)
                loss_critic.backward()
                opt_critic.step()

                # Weight clipping zgodnie z WGAN / SteganoGAN
                with torch.no_grad():
                    for p in critic.parameters():
                        p.clamp_(-0.1, 0.1)

                sum_cgap += float((score_real - score_fake).item())

            # --- Faza 2: wspolny krok Enkodera i Dekodera ---
            for p in critic.parameters():
                p.requires_grad_(False)

            stego_raw = encoder(cover, bits)
            stego_q = quantize_8bit_ste(stego_raw)
            logits = decoder(stego_q)

            loss_bce = bce_fn(logits, bits)
            loss_mse = mse_fn(stego_raw.clamp(-1.0, 1.0), cover)
            # Kara za wychodzenie poza [-1, 1] uczy enkoder kodowac "do srodka" przy pikselach 0 i 255
            loss_oob = torch.relu(stego_raw.abs() - 1.0).pow(2).mean()
            loss_ed = loss_bce + args.mse_weight * loss_mse + 20.0 * loss_oob

            if use_critic:
                loss_adv = -critic(stego_q).mean()
                loss_ed = loss_ed + args.critic_weight * loss_adv

            opt_ed.zero_grad(set_to_none=True)
            loss_ed.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
            opt_ed.step()

            sum_bce += float(loss_bce.item())
            sum_mse += float(loss_mse.item())
            n_batches += 1

        scheduler_ed.step()

        # Walidacja na DIV2K_valid_HR (czyste + wersja z szumem i nasyceniem 0/255)
        val_ber, val_psnr, rs_bpp = evaluate_validation(encoder, decoder, val_crops, args.data_depth, device)
        history["val_ber"].append(val_ber)
        history["val_psnr"].append(val_psnr)
        history["rs_bpp"].append(rs_bpp)

        elapsed = time.time() - t0
        cgap_str = f" | c_gap={sum_cgap / n_batches:+.4f}" if use_critic else " | warmup"
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:4.1f}s) | "
            f"bce={sum_bce / n_batches:.4f} | mse={sum_mse / n_batches:.5f}{cgap_str} | "
            f"val_BER={val_ber * 100:5.3f}% | val_PSNR={val_psnr:5.2f} dB | RS-BPP={rs_bpp:.3f}",
            flush=True,
        )

        # Zapis checkpointu: w trybie fine-tune (--resume) zapisujemy koncowe/najlepsze wagi z niskim BCE treningowym
        should_save = False
        if args.resume is not None:
            train_bce_avg = sum_bce / n_batches
            if val_ber <= 0.005 and (-train_bce_avg) > best_score:
                best_score = -train_bce_avg
                should_save = True
        elif val_ber <= 0.005:
            found_low_ber = True
            if val_psnr > best_score:
                best_score = val_psnr
                should_save = True
        elif not found_low_ber and val_ber < best_ber_fallback:
            best_ber_fallback = val_ber
            should_save = True

        if should_save:
            torch.save(
                {
                    "encoder_state": encoder.state_dict(),
                    "decoder_state": decoder.state_dict(),
                    "data_depth": args.data_depth,
                    "hidden_size": args.hidden_size,
                    "val_ber": val_ber,
                    "val_psnr": val_psnr,
                    "epoch": epoch,
                },
                args.out,
            )
            print(f"  -> Zapisano najlepszy checkpoint do {args.out} (BER={val_ber*100:.3f}%, PSNR={val_psnr:.2f} dB)", flush=True)

        if epoch % 4 == 0 or epoch == args.epochs:
            sanity_check_project_images(encoder, decoder, args.data_depth, device)

    save_training_chart(history, Path("results/charts/steganogan_training.png"))
    print(f"\nTrening zakonczony w {(time.time() - start_all) / 60:.1f} min. Wykres: results/charts/steganogan_training.png")


if __name__ == "__main__":
    main()
