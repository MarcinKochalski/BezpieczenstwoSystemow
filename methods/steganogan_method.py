"""
METODA D: steganografia neuronowa SteganoGAN (Dense Encoder-Decoder + WGAN Critic)
z kompresja lzma i korekcja bledow Reed-Solomon (ECC).

Zgodna z kontraktem methods/base.py:
  - hide(image_path, exe_path, output_path) -> output_path
  - extract(stego_path, output_path) -> output_path

Jak dziala:
  1. EXE kompresujemy przez lzma i zabezpieczamy kodem Reed-Solomon + przeplotem
     bitow (stego_ml/ecc_codec.py).
  2. Wytrenowany DenseEncoder (stego_ml/models.py) chowa mape bitow (D=1, H, W)
     bezposrednio w pikselach obrazu (kafelkowanie 512x512, bezpieczne dla 4K
     i 4 GB VRAM).
  3. DenseDecoder odczytuje przyblizone bity ze stego-obrazu, a Reed-Solomon
     naprawia ewentualne pojedyncze bledy sieci, przywracajac 100% dokladny
     plik EXE (zgodny SHA-256) na bezstratnym PNG.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from methods.base import _ensure_parent_dir
from stego_ml.ecc_codec import decode_bits_to_exe, encode_exe_to_bits
from stego_ml.models import DenseDecoder, DenseEncoder, decode_image_tiled, encode_image_tiled

MODEL_PATH = Path("models/steganogan_d1.pt")
JPEG_QUALITY = 85

_CACHE: dict[str, object] = {}


def _load_models() -> tuple[DenseEncoder, DenseDecoder, int, torch.device]:
    if "models" in _CACHE:
        return _CACHE["models"]  # type: ignore[return-value]

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Brak wytrenowanego modelu {MODEL_PATH}. Uruchom najpierw: python train_steganogan.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    data_depth = int(ckpt["data_depth"])
    hidden_size = int(ckpt["hidden_size"])

    encoder = DenseEncoder(data_depth=data_depth, hidden_size=hidden_size).to(device)
    decoder = DenseDecoder(data_depth=data_depth, hidden_size=hidden_size).to(device)
    encoder.load_state_dict(ckpt["encoder_state"])
    decoder.load_state_dict(ckpt["decoder_state"])
    encoder.eval()
    decoder.eval()

    _CACHE["models"] = (encoder, decoder, data_depth, device)
    return encoder, decoder, data_depth, device


def hide(image_path: str, exe_path: str, output_path: str) -> str:
    _ensure_parent_dir(output_path)
    encoder, _, data_depth, device = _load_models()

    with Image.open(image_path) as img:
        cover_rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    h, w, _ = cover_rgb.shape
    exe_bytes = Path(exe_path).read_bytes()

    bits_1d = encode_exe_to_bits(exe_bytes, total_bits=data_depth * h * w)
    bits_map = bits_1d.reshape(data_depth, h, w)

    stego_rgb = encode_image_tiled(encoder, cover_rgb, bits_map, device)
    stego_img = Image.fromarray(stego_rgb, mode="RGB")

    suffix = Path(output_path).suffix.lower()
    if suffix == ".png":
        stego_img.save(output_path, format="PNG")
    elif suffix in (".jpg", ".jpeg"):
        stego_img.save(output_path, format="JPEG", quality=JPEG_QUALITY)
    else:
        raise ValueError(f"Nieobslugiwany format wyjsciowy: {suffix}")

    return output_path


def extract(stego_path: str, output_path: str) -> str:
    _ensure_parent_dir(output_path)
    _, decoder, _, device = _load_models()

    with Image.open(stego_path) as img:
        stego_rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    pred_bits_map = decode_image_tiled(decoder, stego_rgb, device)
    exe_bytes = decode_bits_to_exe(pred_bits_map.reshape(-1))

    Path(output_path).write_bytes(exe_bytes)
    return output_path
