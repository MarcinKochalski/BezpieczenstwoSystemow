"""
Warstwa kodowania binarnego: EXE <-> tablica bitow (0/1) z kompresja lzma,
korekcja bledow Reed-Solomon (ECC) i deterministycznym przeplotem (interleaving).

Ten modul NIE zalezy od PyTorcha ani od obrazow - mozna go testowac osobno
i reuzyc 1:1 w przyszlym etapie (np. 3D woksele Minecrafta).

Format zakodowanego strumienia (przed rozbiciem na bity i przeplotem):
  1. Naglowek (16 B surowo -> 64 B po RS z nsym=48):
       [MAGIC: 8 B = b"P22SGAN1"] [comp_len: 4 B big-endian] [crc32: 4 B big-endian]
     Wzmocniony blok RS(64, 16) naprawia do 24 uszkodzonych bajtow z 64 (37.5%).
  2. Dane skompresowane lzma (comp_len B -> bloki RS z nsym=64):
     Kazdy blok RS(255, 191) naprawia do 32 uszkodzonych bajtow (12.5% bajtow).

Przeplot (interleaving):
  Wszystkie sloty bitowe [0 .. total_bits-1] sa deterministycznie permutowane
  z uzyciem stalego ziarna (seed). Dzieki temu:
    - lokalne skupiska bledow (np. z ostrej krawedzi obrazu) rozpraszaja sie
      rownomiernie po wszystkich blokach RS, zamiast przeciazac jeden blok,
    - nieuzywane sloty wypelniane sa zrownowazonymi losowymi bitami 0/1.
"""

from __future__ import annotations

import lzma
import math
import zlib

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

MAGIC = b"P22SG02"  # 7 bajtow (+ 1 B rep_factor = 8 B)
HEADER_RAW_BYTES = 16  # 7 B MAGIC + 1 B rep + 4 B comp_len + 4 B crc32
HEADER_RS_NSYM = 48  # 16 + 48 = 64 B (koryguje do 24 blednych bajtow = 37.5%)
HEADER_ENC_BYTES = HEADER_RAW_BYTES + HEADER_RS_NSYM  # 64 B = 512 bitow

DATA_RS_NSYM = 128  # RS(255, 127): 127 B danych + 128 B parzystosci (koryguje do 64 B/blok = 25.1%)
DATA_RS_K = 255 - DATA_RS_NSYM  # 127 B danych na blok

DEFAULT_INTERLEAVE_SEED = 2026022


def _encoded_data_len(comp_len: int) -> int:
    """Oblicza dokladna dlugosc w bajtach po kodowaniu RSCodec(DATA_RS_NSYM)."""
    if comp_len == 0:
        return 0
    num_blocks = math.ceil(comp_len / DATA_RS_K)
    return comp_len + num_blocks * DATA_RS_NSYM


def required_bits_for_exe(exe_bytes: bytes) -> int:
    """Zwraca minimalna liczbe bitow wymagana do zakodowania exe_bytes (lzma + RS, rep=1)."""
    compressed = lzma.compress(exe_bytes)
    total_bytes = HEADER_ENC_BYTES + _encoded_data_len(len(compressed))
    return total_bytes * 8


VALID_REPS = (21, 15, 11, 7, 5, 3, 1)


def _header_repetition(total_bits: int) -> int:
    """Dla duzych nosnikow (>= 2M bitow, np. 4K) wzmacnia naglowek 15x glosowaniem (tylko 7.7 KB)."""
    return 15 if total_bits >= 2_000_000 else 1


def _choose_repetition(data_bits_len: int, available_data_bits: int) -> int:
    """Wybiera najwieksza nieparzysta krotnosc powtorzen z VALID_REPS, ktora miesci sie w nosniku."""
    for rep in VALID_REPS:
        if data_bits_len * rep <= available_data_bits:
            return rep
    return 1


def encode_exe_to_bits(
    exe_bytes: bytes,
    total_bits: int,
    seed: int = DEFAULT_INTERLEAVE_SEED,
) -> np.ndarray:
    """
    Koduje bajty EXE do 1D tablicy bitow uint8 (0 lub 1) o dlugosci total_bits,
    gotowej do uformowania w tensor (D, H, W) dla enkodera SteganoGAN.

    Stosuje kod kaskadowy (concatenated ECC):
      - kod zewnetrzny: Reed-Solomon RS(255, 127)
      - kod wewnetrzny: adaptacyjne glosowanie wiekszosciowe (do 21x),
        automatycznie wlaczane gdy nosnik ma nadmiar pojemnosci (np. 4K).
    """
    compressed = lzma.compress(exe_bytes)
    crc = zlib.crc32(compressed) & 0xFFFFFFFF

    data_rs = RSCodec(DATA_RS_NSYM)
    data_enc = bytes(data_rs.encode(compressed)) if compressed else b""
    assert len(data_enc) == _encoded_data_len(len(compressed))

    rep_hdr = _header_repetition(total_bits)
    header_bits_single = HEADER_ENC_BYTES * 8
    header_bits_total = header_bits_single * rep_hdr
    data_bits = np.unpackbits(np.frombuffer(data_enc, dtype=np.uint8)) if data_enc else np.empty(0, dtype=np.uint8)

    available_data_bits = total_bits - header_bits_total
    if data_bits.size > available_data_bits:
        raise ValueError(
            f"Za mala pojemnosc nosnika dla zakodowanego EXE (lzma+RS): "
            f"potrzeba {header_bits_total + data_bits.size} bitow, dostepne {total_bits} bitow."
        )

    rep = _choose_repetition(data_bits.size, available_data_bits)

    header_raw = MAGIC + bytes([rep]) + len(compressed).to_bytes(4, "big") + crc.to_bytes(4, "big")
    assert len(header_raw) == HEADER_RAW_BYTES

    header_rs = RSCodec(HEADER_RS_NSYM)
    header_enc = bytes(header_rs.encode(header_raw))
    assert len(header_enc) == HEADER_ENC_BYTES
    header_bits = np.unpackbits(np.frombuffer(header_enc, dtype=np.uint8))
    repeated_header_bits = np.tile(header_bits, rep_hdr) if rep_hdr > 1 else header_bits

    repeated_data_bits = np.tile(data_bits, rep) if data_bits.size > 0 else data_bits
    payload_bits = np.concatenate([repeated_header_bits, repeated_data_bits])

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_bits)

    # Wypelniamy calosc zrownowazonym losowym szumem 0/1, a potem wpisujemy nasz payload
    out_bits = rng.integers(0, 2, size=total_bits, dtype=np.uint8)
    out_bits[perm[: payload_bits.size]] = payload_bits
    return out_bits


def decode_bits_to_exe(
    bits: np.ndarray,
    seed: int = DEFAULT_INTERLEAVE_SEED,
) -> bytes:
    """
    Dekoduje 1D tablice bitow (0 lub 1) zwrocona przez dekoder sieci:
      odwrotny przeplot -> RS naglowka -> glosowanie wiekszosciowe (rep) ->
      RS danych -> CRC32 -> lzma.decompress.

    Rzuca ValueError, jesli nie udalo sie odzyskac poprawnego pliku EXE.
    """
    flat_bits = np.asarray(bits, dtype=np.uint8).reshape(-1) & 1
    total_bits = flat_bits.size
    rep_hdr = _header_repetition(total_bits)
    header_bits_single = HEADER_ENC_BYTES * 8
    header_bits_total = header_bits_single * rep_hdr

    if total_bits < header_bits_total:
        raise ValueError(
            f"Za malo bitow na naglowek ECC: dostano {total_bits}, potrzeba min. {header_bits_total}."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_bits)

    # 1. Odczyt, glosowanie (jesli rep_hdr > 1) i korekcja naglowka (64 B -> 16 B)
    raw_hdr_bits = flat_bits[perm[:header_bits_total]]
    if rep_hdr > 1:
        hdr_votes = raw_hdr_bits.reshape(rep_hdr, header_bits_single).sum(axis=0)
        header_enc_bits = (hdr_votes > (rep_hdr // 2)).astype(np.uint8)
    else:
        header_enc_bits = raw_hdr_bits
    header_enc_bytes = np.packbits(header_enc_bits).tobytes()

    header_rs = RSCodec(HEADER_RS_NSYM)
    try:
        header_raw = bytes(header_rs.decode(header_enc_bytes)[0])
    except ReedSolomonError as e:
        raise ValueError(f"Nie udalo sie skorygowac naglowka Reed-Solomon: {e}") from e

    if len(header_raw) != HEADER_RAW_BYTES or header_raw[: len(MAGIC)] != MAGIC:
        raise ValueError(
            f"Niepoprawna sygnatura w naglowku ECC (oczekiwano {MAGIC!r}, dostano {header_raw[:len(MAGIC)]!r})."
        )

    rep = header_raw[7]
    if rep not in VALID_REPS:
        raise ValueError(f"Niepoprawna krotnosc powtorzen w naglowku ECC: {rep}.")

    comp_len = int.from_bytes(header_raw[8:12], "big")
    expected_crc = int.from_bytes(header_raw[12:16], "big")

    data_enc_len = _encoded_data_len(comp_len)
    single_data_bits = data_enc_len * 8
    total_needed_bits = header_bits_total + single_data_bits * rep
    if total_needed_bits > total_bits:
        raise ValueError(
            f"Naglowek deklaruje {comp_len} B skompresowanych danych ({total_needed_bits} bitow z RS/rep={rep}), "
            f"co przekracza pojemnosc nosnika ({total_bits} bitow)."
        )

    # 2. Odczyt, glosowanie wiekszosciowe (jesli rep > 1) i korekcja RS danych
    if comp_len == 0:
        compressed = b""
    else:
        raw_rep_bits = flat_bits[perm[header_bits_total:total_needed_bits]]
        if rep > 1:
            votes = raw_rep_bits.reshape(rep, single_data_bits).sum(axis=0)
            data_enc_bits = (votes > (rep // 2)).astype(np.uint8)
        else:
            data_enc_bits = raw_rep_bits

        data_enc_bytes = np.packbits(data_enc_bits).tobytes()
        data_rs = RSCodec(DATA_RS_NSYM)
        try:
            compressed = bytes(data_rs.decode(data_enc_bytes)[0])
        except ReedSolomonError as e:
            raise ValueError(f"Za duzo bledow bitowych - Reed-Solomon nie naprawil danych: {e}") from e

    # 3. Weryfikacja integralnosci CRC32
    actual_crc = zlib.crc32(compressed) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"Niezgodnosc sumy kontrolnej CRC32 po dekodowaniu RS "
            f"(oczekiwano {expected_crc:#010x}, dostano {actual_crc:#010x})."
        )

    # 4. Dekompresja lzma
    try:
        return lzma.decompress(compressed)
    except lzma.LZMAError as e:
        raise ValueError(f"Blad dekompresji lzma: {e}") from e
