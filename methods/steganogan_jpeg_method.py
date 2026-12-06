"""
METODA E: steganografia neuronowa SteganoGAN + MBRS Noise Layer
(trenowana z DiffJPEG + prawdziwym Pillow JPEG q=85) z kompresja lzma
i kaskadowym kodem korekcji bledow ECC (Reed-Solomon + adaptacyjne glosowanie).

Osobna metoda wzgledem methods/steganogan_method.py, aby w results.csv,
resave_results.csv i na wykresach mozna bylo bezposrednio porownac
wariant trenowany pod PNG (steganogan) z wariantem uodpornionym na JPEG
(steganogan_jpeg).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from methods.base import _ensure_parent_dir
from stego_ml.ecc_codec import decode_bits_to_exe, encode_exe_to_bits
from stego_ml.models import DenseDecoder, DenseEncoder, decode_image_tiled, encode_image_tiled

MODEL_PATH = Path("models/steganogan_jpeg.pt")
JPEG_QUALITY = 85
TILE_OVERLAP = 24  # promien pola recepcyjnego dla dilated=True to 8 px -> 24 px daje 3x zapas

_CACHE: dict[str, object] = {}


def _load_models() -> tuple[DenseEncoder, DenseDecoder, int, torch.device]:
    if "models" in _CACHE:
        return _CACHE["models"]  # type: ignore[return-value]

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Brak wytrenowanego modelu {MODEL_PATH}. Uruchom najpierw: python train_steganogan_jpeg.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    data_depth = int(ckpt["data_depth"])
    hidden_size = int(ckpt["hidden_size"])
    dilated = bool(ckpt.get("dilated", True))

    encoder = DenseEncoder(data_depth=data_depth, hidden_size=hidden_size, dilated=dilated).to(device)
    decoder = DenseDecoder(data_depth=data_depth, hidden_size=hidden_size, dilated=dilated).to(device)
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

    stego_rgb = encode_image_tiled(encoder, cover_rgb, bits_map, device, overlap=TILE_OVERLAP)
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

    pred_bits_map = decode_image_tiled(decoder, stego_rgb, device, overlap=TILE_OVERLAP)
    exe_bytes = decode_bits_to_exe(pred_bits_map.reshape(-1))

    Path(output_path).write_bytes(exe_bytes)
    return output_path
