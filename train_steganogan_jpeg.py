"""
Skrypt treningowy dla SteganoGAN-JPEG (Dense Dilated Encoder-Decoder + WGAN Critic
+ MBRS Noise Layer: DiffJPEG + Real Pillow JPEG + Identity).

Osobny wariant eksperymentalny wzgledem train_steganogan.py, pozwalajacy porownac
w raporcie dwa podejscia na osobnych wykresach:
  - models/steganogan_d1.pt   + results/charts/steganogan_training.png       (bez szumu JPEG)
  - models/steganogan_jpeg.pt + results/charts/steganogan_jpeg_training.png  (z MBRS JPEG)

Uzycie (w srodowisku conda pytorchCuda):
    python train_steganogan_jpeg.py --epochs 25 --steps-per-epoch 250 --batch-size 16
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
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from stego_ml.ecc_codec import decode_bits_to_exe, encode_exe_to_bits
from stego_ml.jpeg_noise import MBRSNoiseLayer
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
from train_steganogan import StegoTrainDataset, load_val_crops

JPEG_QUALITY = 85
TILE_OVERLAP = 24  # promien pola recepcyjnego dla dilated=True to 8 px -> 24 px daje 3x zapas


@torch.no_grad()
def evaluate_validation_dual(
    encoder: DenseEncoder,
    decoder: DenseDecoder,
    val_crops: list[np.ndarray],
    data_depth: int,
    device: torch.device,
) -> tuple[float, float, float]:
    """
    Podwojna walidacja na DIV2K_valid_HR:
      - val_ber_png:   BER po prawdziwej kwantyzacji 8-bit (PNG)
      - val_ber_jpg85: BER po prawdziwym zapisie Pillow JPEG (quality=85)
      - val_psnr:      jakosc wizualna stego-obrazu przed kompresja JPEG (dB)
    """
    encoder.eval()
    decoder.eval()
    rng = np.random.default_rng(42)

    total_bits = 0
    wrong_png = 0
    wrong_jpg = 0
    psnr_list = []

    for rgb in val_crops:
        h, w, _ = rgb.shape
        bits = rng.integers(0, 2, size=(data_depth, h, w), dtype=np.uint8)

        cover_t = rgb_uint8_to_tensor(rgb).to(device)
        bits_t = torch.from_numpy(bits.astype(np.float32)).unsqueeze(0).to(device)

        stego_t = encoder(cover_t, bits_t)
        stego_rgb = tensor_to_rgb_uint8(stego_t)

        # 1) Odczyt bezstratny (PNG)
        pred_png = (decoder(rgb_uint8_to_tensor(stego_rgb).to(device)).squeeze(0) >= 0.0).to(torch.uint8).cpu().numpy()
        wrong_png += int(np.sum(pred_png != bits))

        # 2) Odczyt po prawdziwym Pillow JPEG quality=85
        buf = io.BytesIO()
        Image.fromarray(stego_rgb, mode="RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
        buf.seek(0)
        jpg_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
        pred_jpg = (decoder(rgb_uint8_to_tensor(jpg_rgb).to(device)).squeeze(0) >= 0.0).to(torch.uint8).cpu().numpy()
        wrong_jpg += int(np.sum(pred_jpg != bits))

        total_bits += bits.size
        mse = float(np.mean((rgb.astype(np.float64) - stego_rgb.astype(np.float64)) ** 2))
        psnr = 100.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
        psnr_list.append(psnr)

    return wrong_png / max(total_bits, 1), wrong_jpg / max(total_bits, 1), float(np.mean(psnr_list))


@torch.no_grad()
def sanity_check_png_and_jpg(
    encoder: DenseEncoder,
    decoder: DenseDecoder,
    data_depth: int,
    device: torch.device,
) -> None:
    """Test end-to-end (PNG oraz prawdziwy JPEG q=85 + ECC + SHA-256) na obrazach projektu."""
    exe_path = Path("data/exe_samples/test_program.exe")
    if not exe_path.exists():
        return
    exe_bytes = exe_path.read_bytes()

    for stem in ("photo_like", "flat_graphic", "high_res"):
        img_path = Path("data/images") / f"{stem}.png"
        if not img_path.exists():
            continue
        cover_rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        h, w, _ = cover_rgb.shape

        bits_1d = encode_exe_to_bits(exe_bytes, total_bits=data_depth * h * w)
        bits_map = bits_1d.reshape(data_depth, h, w)
        stego_rgb = encode_image_tiled(encoder, cover_rgb, bits_map, device, overlap=TILE_OVERLAP)

        mse = float(np.mean((cover_rgb.astype(np.float64) - stego_rgb.astype(np.float64)) ** 2))
        psnr = 100.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)

        # PNG
        pred_png = decode_image_tiled(decoder, stego_rgb, device, overlap=TILE_OVERLAP)
        ber_png = float(np.mean(pred_png != bits_map))
        try:
            ok_png = decode_bits_to_exe(pred_png.reshape(-1)) == exe_bytes
        except ValueError:
            ok_png = False

        # JPEG quality=85
        buf = io.BytesIO()
        Image.fromarray(stego_rgb, mode="RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
        buf.seek(0)
        jpg_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
        pred_jpg = decode_image_tiled(decoder, jpg_rgb, device, overlap=TILE_OVERLAP)
        ber_jpg = float(np.mean(pred_jpg != bits_map))
        try:
            ok_jpg = decode_bits_to_exe(pred_jpg.reshape(-1)) == exe_bytes
        except ValueError:
            ok_jpg = False

        print(
            f"    [e2e {stem:12s}] PSNR={psnr:5.2f} dB | "
            f"PNG: BER={ber_png*100:5.2f}% ({'OK' if ok_png else 'FAIL'}) | "
            f"JPG85: BER={ber_jpg*100:5.2f}% ({'OK' if ok_jpg else 'FAIL'})",
            flush=True,
        )


def save_training_chart_jpeg(history: dict[str, list[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["val_ber_png"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(epochs, [b * 100.0 for b in history["val_ber_png"]], marker="o", linewidth=2, label="BER na PNG (bezstratny)")
    ax1.plot(epochs, [b * 100.0 for b in history["val_ber_jpg85"]], marker="s", linewidth=2, label="BER po Pillow JPEG (q=85)")
    ax1.axhline(50.0, color="gray", linestyle=":", alpha=0.7, label="50% (losowy szum / brak MBRS)")
    ax1.set_title("SteganoGAN + MBRS: blad bitowy (BER) PNG vs JPEG q=85")
    ax1.set_xlabel("Epoka")
    ax1.set_ylabel("BER (%)")
    ax1.set_ylim(0, 55)
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["val_psnr"], marker="o", color="green", linewidth=2)
    ax2.set_title("SteganoGAN + MBRS: jakosc wizualna stego-obrazu (PSNR)")
    ax2.set_xlabel("Epoka")
    ax2.set_ylabel("PSNR (dB)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening SteganoGAN + MBRS Noise Layer (DiffJPEG + Real JPEG).")
    parser.add_argument("--data-depth", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Epoki rozruchu bez szumu JPEG i Krytyka")
    parser.add_argument("--mse-weight", type=float, default=20.0, help="Waga straty MSE (lagodniejsza pod JPEG)")
    parser.add_argument("--critic-weight", type=float, default=0.03, help="Waga straty Krytyka WGAN")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("models/steganogan_jpeg.pt"))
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
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    print("Wczytuje wycinki walidacyjne z data/datasets/DIV2K_valid_HR...")
    val_crops = load_val_crops(Path("data/datasets/DIV2K_valid_HR"), crop_size=256, max_images=100)
    print(f"Train: {len(train_ds.div2k_files)} DIV2K + {len(train_ds.coco_files)} COCO + 20% synth + 25% noise | Val: {len(val_crops)} DIV2K")

    encoder = DenseEncoder(data_depth=args.data_depth, hidden_size=args.hidden_size, dilated=True).to(device)
    decoder = DenseDecoder(data_depth=args.data_depth, hidden_size=args.hidden_size, dilated=True).to(device)
    critic = BasicCritic(hidden_size=args.hidden_size).to(device)
    noise_layer = MBRSNoiseLayer(p_identity=0.20, p_diff_jpeg=0.45, q_min=80, q_max=90, real_quality=JPEG_QUALITY).to(device)

    n_params = sum(p.numel() for m in (encoder, decoder, critic) for p in m.parameters())
    print(f"Model SteganoGAN-JPEG (dilated=True, hidden={args.hidden_size}): {n_params:,} parametrow")

    opt_ed = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)
    scheduler_ed = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ed, T_max=args.epochs, eta_min=1e-4)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=1e-4)

    bce_fn = nn.BCEWithLogitsLoss()
    mse_fn = nn.MSELoss()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    history: dict[str, list[float]] = {"val_ber_png": [], "val_ber_jpg85": [], "val_psnr": []}

    best_jpg_ber = 1.0
    start_all = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        encoder.train()
        decoder.train()
        critic.train()

        use_noise = epoch > args.warmup_epochs
        use_critic = epoch > args.warmup_epochs + 1
        sum_bce = 0.0
        sum_mse = 0.0
        sum_cgap = 0.0
        n_batches = 0

        for cover in train_loader:
            cover = cover.to(device, non_blocking=True)
            b, _, h, w = cover.shape
            bits = torch.randint(0, 2, (b, args.data_depth, h, w), device=device, dtype=torch.float32)

            # --- Faza 1: Krytyk WGAN (ocenia stego PRZED kompresja JPEG) ---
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

                with torch.no_grad():
                    for p in critic.parameters():
                        p.clamp_(-0.1, 0.1)

                sum_cgap += float((score_real - score_fake).item())

            # --- Faza 2: Enkoder -> MBRS Noise Layer -> Dekoder ---
            for p in critic.parameters():
                p.requires_grad_(False)

            stego_raw = encoder(cover, bits)
            if use_noise:
                stego_noisy, _ = noise_layer(stego_raw)
            else:
                stego_noisy = quantize_8bit_ste(stego_raw)

            logits = decoder(stego_noisy)

            loss_bce = bce_fn(logits, bits)
            loss_mse = mse_fn(stego_raw.clamp(-1.0, 1.0), cover)
            loss_oob = torch.relu(stego_raw.abs() - 1.0).pow(2).mean()
            loss_ed = loss_bce + args.mse_weight * loss_mse + 20.0 * loss_oob

            if use_critic:
                stego_q = quantize_8bit_ste(stego_raw)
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

        val_ber_png, val_ber_jpg85, val_psnr = evaluate_validation_dual(
            encoder, decoder, val_crops, args.data_depth, device
        )
        history["val_ber_png"].append(val_ber_png)
        history["val_ber_jpg85"].append(val_ber_jpg85)
        history["val_psnr"].append(val_psnr)

        elapsed = time.time() - t0
        phase = "warmup" if not use_noise else (f"c_gap={sum_cgap / n_batches:+.4f}" if use_critic else "mbrs-only")
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:4.1f}s) | "
            f"bce={sum_bce / n_batches:.4f} | mse={sum_mse / n_batches:.5f} | {phase} | "
            f"BER_PNG={val_ber_png*100:5.2f}% | BER_JPG85={val_ber_jpg85*100:5.2f}% | PSNR={val_psnr:5.2f} dB",
            flush=True,
        )

        # Zapisujemy checkpoint o najnizszym BER po prawdziwym JPEG q=85 (przy sensownym PSNR)
        if use_noise and val_ber_jpg85 < best_jpg_ber and val_psnr >= 25.0:
            best_jpg_ber = val_ber_jpg85
            torch.save(
                {
                    "encoder_state": encoder.state_dict(),
                    "decoder_state": decoder.state_dict(),
                    "data_depth": args.data_depth,
                    "hidden_size": args.hidden_size,
                    "dilated": True,
                    "val_ber_png": val_ber_png,
                    "val_ber_jpg85": val_ber_jpg85,
                    "val_psnr": val_psnr,
                    "epoch": epoch,
                },
                args.out,
            )
            print(
                f"  -> Zapisano najlepszy checkpoint do {args.out} "
                f"(BER_PNG={val_ber_png*100:.2f}%, BER_JPG85={val_ber_jpg85*100:.2f}%, PSNR={val_psnr:.2f} dB)",
                flush=True,
            )

        if epoch % 5 == 0 or epoch == args.epochs:
            sanity_check_png_and_jpg(encoder, decoder, args.data_depth, device)

    save_training_chart_jpeg(history, Path("results/charts/steganogan_jpeg_training.png"))
    print(
        f"\nTrening SteganoGAN-JPEG zakonczony w {(time.time() - start_all) / 60:.1f} min. "
        f"Wykres: results/charts/steganogan_jpeg_training.png"
    )


if __name__ == "__main__":
    main()
