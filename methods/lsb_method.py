"""
METODA C: steganografia LSB (Least Significant Bit) w pikselach obrazu.

Zamiast dopisywac dane na koncu pliku (append) lub w polach opisowych
(metadata), ukrywamy bity pliku EXE bezposrednio w najmniej znaczacych
bitach (bit 0) kanalow RGB kolejnych pikseli obrazu:

    wartosc_kanalu = (wartosc_kanalu & 0xFE) | bit_payloadu

Zmiana wartosci kanalu o co najwyzej +/-1 (z zakresu 0..255) jest
praktycznie niewidoczna dla ludzkiego oka (PSNR > 50 dB), a struktura
pliku PNG/JPG pozostaje w 100% standardowa (detect.py nie widzi anomalii).

Format ukrywanego strumienia bajtow (przed rozbiciem na bity):
    [MAGIC: 8 bajtow]  [DLUGOSC EXE: 8 bajtow, big-endian]  [DANE EXE]

Zachowanie wzgledem formatow:
  - PNG (kompresja bezstratna): wartosci pikseli zapisuja sie dokladnie
    takie same, wiec extract() odzyskuje 100% identyczny EXE (SHA-256)
    i metoda przetrwa nawet ponowny zapis PNG (resave_test.py).
  - JPG (kompresja stratna DCT): kwantyzacja JPEG niszczy najmniej
    znaczace bity pikseli juz w momencie zapisu - dlatego na JPG
    extract() nie odnajdzie poprawnego naglowka/danych. To naturalne
    ograniczenie klasycznego LSB i bezposrednia motywacja pod metody
    odporne (DCT lub sieci neuronowe typu HiDDeN/MBRS).
"""

from pathlib import Path

import numpy as np
from PIL import Image

from methods.base import _ensure_parent_dir

MAGIC = b"P22LSB01"  # 8 bajtow - sygnatura naszego formatu LSB
LEN_BYTES = 8  # dlugosc EXE zapisana jako 8-bajtowa liczba big-endian
HEADER_BYTES = len(MAGIC) + LEN_BYTES  # 16 bajtow = 128 bitow
JPEG_QUALITY = 85  # ta sama jakosc co w generate_test_images.py i resave_test.py


def capacity_bytes(image_path: str) -> int:
    """Zwraca maksymalna liczbe bajtow payloadu (bez naglowka), jaka zmiesci obraz w 1-bit LSB."""
    with Image.open(image_path) as img:
        w, h = img.size
    total_bits = w * h * 3  # 1 bit na kazdy z 3 kanalow (R, G, B)
    return max(0, total_bits // 8 - HEADER_BYTES)


def hide(image_path: str, exe_path: str, output_path: str) -> str:
    _ensure_parent_dir(output_path)

    with Image.open(image_path) as img:
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)

    exe_bytes = Path(exe_path).read_bytes()
    payload = MAGIC + len(exe_bytes).to_bytes(LEN_BYTES, "big") + exe_bytes

    # Rozbijamy bajty payloadu na ciag pojedynczych bitow (0 lub 1), MSB-first
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))

    flat = rgb.reshape(-1)
    if bits.size > flat.size:
        raise ValueError(
            f"Obraz {image_path} ma za mala pojemnosc dla {exe_path}: "
            f"potrzeba {bits.size} bitow ({len(payload)} B), "
            f"dostepne {flat.size} bitow ({flat.size // 8} B)."
        )

    # Zerujemy najmniej znaczacy bit (& 0xFE = 0b11111110) i wpisujemy nasz bit (| bit)
    stego_flat = flat.copy()
    stego_flat[: bits.size] = (stego_flat[: bits.size] & 0xFE) | bits
    stego_rgb = stego_flat.reshape(rgb.shape)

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

    with Image.open(stego_path) as img:
        flat = np.array(img.convert("RGB"), dtype=np.uint8).reshape(-1)

    header_bits_count = HEADER_BYTES * 8
    if flat.size < header_bits_count:
        raise ValueError(f"Obraz {stego_path} jest za maly, aby zawierac naglowek LSB.")

    # Odczytujemy najmlodszy bit (& 1) z pierwszych 128 wartosci kanalow i skladamy w 16 bajtow
    header_bits = flat[:header_bits_count] & 1
    header = np.packbits(header_bits).tobytes()

    if header[: len(MAGIC)] != MAGIC:
        raise ValueError(
            f"Nie znaleziono sygnatury {MAGIC!r} w bitach LSB obrazu {stego_path} "
            "(brak ukrytych danych lub bity zostaly zniszczone np. przez stratna kompresje JPG)."
        )

    exe_len = int.from_bytes(header[len(MAGIC) : HEADER_BYTES], "big")
    total_bits_count = (HEADER_BYTES + exe_len) * 8
    if total_bits_count > flat.size:
        raise ValueError(
            f"Uszkodzony naglowek LSB w {stego_path}: zadeklarowano {exe_len} B, "
            f"co przekracza pojemnosc obrazu ({flat.size // 8} B)."
        )

    exe_bits = flat[header_bits_count:total_bits_count] & 1
    exe_bytes = np.packbits(exe_bits).tobytes()

    Path(output_path).write_bytes(exe_bytes)
    return output_path
