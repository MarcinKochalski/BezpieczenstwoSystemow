"""
Architektura SteganoGAN (Zhang et al., 2019 - arXiv:1901.03892) w wariancie
DenseEncoder + DenseDecoder + BasicCritic (WGAN).

Kluczowe elementy inzynierskie:
  - Zakres wartosci pikseli w sieci: [-1.0, 1.0].
  - quantize_8bit_ste(): symuluje zaokraglenie pikseli do 8-bitowego uint8
    (0..255) juz podczas treningu z uzyciem Straight-Through Estimatora (STE),
    dzieki czemu nie ma rozjazdu miedzy float32 w treningu a zapisem do PNG.
  - encode_image_tiled() / decode_image_tiled(): kafelkowanie 512x512 z
    zakladka 16 px (pole recepcyjne 4 warstw 3x3 to promien 4 px), dzieki
    czemu obrazy 4K (3840x2160) przetwarzaja sie bez zadnych szwow na granicach kafelkow.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def quantize_8bit_ste(x: torch.Tensor) -> torch.Tensor:
    """
    Kwantyzacja tensora z [-1, 1] do siatki 256 poziomow 8-bitowych (uint8)
    z przepuszczaniem gradientu 1:1 (Straight-Through Estimator).
    """
    x_clamped = x.clamp(-1.0, 1.0)
    x_q = torch.round((x_clamped + 1.0) * 127.5) / 127.5 - 1.0
    return x_clamped + (x_q - x_clamped).detach()


def _conv_block(in_channels: int, out_channels: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation),
        nn.LeakyReLU(0.2, inplace=True),
        nn.BatchNorm2d(out_channels),
    )


class DenseEncoder(nn.Module):
    """
    W pelni konwolucyjny enkoder z gestymi polaczeniami (DenseNet-style)
    i polaczeniem rezydualnym: stego = cover + delta.

    Wejscie:
      cover: (B, 3, H, W) w [-1, 1]
      data:  (B, D, H, W) w {0.0, 1.0}
    Wyjscie:
      stego: (B, 3, H, W) w [-1, 1] (przed lub po clamp)

    Parametr dilated=True ustawia dilation=2 w warstwach srodkowych (conv2, conv3),
    poszerzajac pole recepcyjne z 9x9 do 17x17 (obejmuje pelne bloki JPEG 8x8)
    bez zwiekszania liczby parametrow.
    """

    def __init__(self, data_depth: int = 1, hidden_size: int = 32, dilated: bool = False) -> None:
        super().__init__()
        self.data_depth = data_depth
        self.hidden_size = hidden_size
        self.dilated = dilated
        mid_dil = 2 if dilated else 1

        self.conv1 = _conv_block(3, hidden_size, dilation=1)
        self.conv2 = _conv_block(hidden_size + data_depth, hidden_size, dilation=mid_dil)
        self.conv3 = _conv_block(2 * hidden_size + data_depth, hidden_size, dilation=mid_dil)
        self.conv4 = nn.Conv2d(3 * hidden_size + data_depth, 3, kernel_size=3, padding=1)

        # Mala inicjalizacja ostatniej warstwy sprawia, ze na starcie treningu
        # delta ~= 0, wiec stego ~= cover od 1. kroku (stabilniejszy start).
        nn.init.normal_(self.conv4.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.conv4.bias)

    def forward(self, cover: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(cover)
        x2 = self.conv2(torch.cat([x1, data], dim=1))
        x3 = self.conv3(torch.cat([x1, x2, data], dim=1))
        delta = self.conv4(torch.cat([x1, x2, x3, data], dim=1))
        return cover + delta


class DenseDecoder(nn.Module):
    """
    W pelni konwolucyjny dekoder z gestymi polaczeniami.

    Wejscie:
      stego:  (B, 3, H, W) w [-1, 1]
    Wyjscie:
      logits: (B, D, H, W) - surowe logity (przed sigmoidem), do BCEWithLogitsLoss.
    """

    def __init__(self, data_depth: int = 1, hidden_size: int = 32, dilated: bool = False) -> None:
        super().__init__()
        self.data_depth = data_depth
        self.hidden_size = hidden_size
        self.dilated = dilated
        mid_dil = 2 if dilated else 1

        self.conv1 = _conv_block(3, hidden_size, dilation=1)
        self.conv2 = _conv_block(hidden_size, hidden_size, dilation=mid_dil)
        self.conv3 = _conv_block(2 * hidden_size, hidden_size, dilation=mid_dil)
        self.conv4 = nn.Conv2d(3 * hidden_size, data_depth, kernel_size=3, padding=1)

    def forward(self, stego: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(stego)
        x2 = self.conv2(x1)
        x3 = self.conv3(torch.cat([x1, x2], dim=1))
        return self.conv4(torch.cat([x1, x2, x3], dim=1))


class BasicCritic(nn.Module):
    """
    Krytyk WGAN oceniajacy "naturalnosc" obrazu (wyzszy wynik = bardziej jak czysty Cover).
    W treningu stosujemy weight clipping do [-0.1, 0.1] zgodnie z praca SteganoGAN.
    """

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _conv_block(3, hidden_size),
            _conv_block(hidden_size, hidden_size),
            _conv_block(hidden_size, hidden_size),
            nn.Conv2d(hidden_size, 1, kernel_size=3, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        score_map = self.layers(image)
        return score_map.mean(dim=(1, 2, 3))


def rgb_uint8_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Konwertuje (H, W, 3) uint8 [0..255] -> (1, 3, H, W) float32 [-1..1]."""
    arr = rgb.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tensor_to_rgb_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Konwertuje (1, 3, H, W) lub (3, H, W) float32 [-1..1] -> (H, W, 3) uint8 [0..255]."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = ((tensor.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return arr.permute(1, 2, 0).numpy()


@torch.no_grad()
def encode_image_tiled(
    encoder: DenseEncoder,
    cover_rgb: np.ndarray,
    bits_map: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 16,
) -> np.ndarray:
    """
    Koduje obraz (H, W, 3) uint8 i mape bitow (D, H, W) uint8 w kafelkach,
    zwracajac stego-obraz (H, W, 3) uint8.

    Zakladka overlap=16 px jest 4x wieksza niz promien pola recepcyjnego (4 px),
    wiec wynik z kafelkow jest identyczny z forward passem na calym obrazie.
    """
    encoder.eval()
    h, w, _ = cover_rgb.shape
    cover_t = rgb_uint8_to_tensor(cover_rgb)  # (1, 3, H, W) na CPU
    bits_t = torch.from_numpy(bits_map.astype(np.float32)).unsqueeze(0)  # (1, D, H, W) na CPU

    out_rgb = np.empty_like(cover_rgb, dtype=np.uint8)

    for y0 in range(0, h, tile_size):
        y1 = min(y0 + tile_size, h)
        in_y0 = max(0, y0 - overlap)
        in_y1 = min(h, y1 + overlap)
        crop_y0 = y0 - in_y0
        crop_y1 = crop_y0 + (y1 - y0)

        for x0 in range(0, w, tile_size):
            x1 = min(x0 + tile_size, w)
            in_x0 = max(0, x0 - overlap)
            in_x1 = min(w, x1 + overlap)
            crop_x0 = x0 - in_x0
            crop_x1 = crop_x0 + (x1 - x0)

            c_tile = cover_t[:, :, in_y0:in_y1, in_x0:in_x1].to(device)
            b_tile = bits_t[:, :, in_y0:in_y1, in_x0:in_x1].to(device)

            stego_tile = encoder(c_tile, b_tile)
            stego_crop = stego_tile[:, :, crop_y0:crop_y1, crop_x0:crop_x1]
            out_rgb[y0:y1, x0:x1, :] = tensor_to_rgb_uint8(stego_crop)

    return out_rgb


@torch.no_grad()
def decode_image_tiled(
    decoder: DenseDecoder,
    stego_rgb: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 16,
) -> np.ndarray:
    """
    Dekoduje obraz (H, W, 3) uint8 w kafelkach, zwracajac tablice bitow (D, H, W) uint8 (0 lub 1).
    """
    decoder.eval()
    h, w, _ = stego_rgb.shape
    stego_t = rgb_uint8_to_tensor(stego_rgb)  # (1, 3, H, W) na CPU

    out_bits = np.empty((decoder.data_depth, h, w), dtype=np.uint8)

    for y0 in range(0, h, tile_size):
        y1 = min(y0 + tile_size, h)
        in_y0 = max(0, y0 - overlap)
        in_y1 = min(h, y1 + overlap)
        crop_y0 = y0 - in_y0
        crop_y1 = crop_y0 + (y1 - y0)

        for x0 in range(0, w, tile_size):
            x1 = min(x0 + tile_size, w)
            in_x0 = max(0, x0 - overlap)
            in_x1 = min(w, x1 + overlap)
            crop_x0 = x0 - in_x0
            crop_x1 = crop_x0 + (x1 - x0)

            s_tile = stego_t[:, :, in_y0:in_y1, in_x0:in_x1].to(device)
            logits_tile = decoder(s_tile)
            logits_crop = logits_tile[:, :, crop_y0:crop_y1, crop_x0:crop_x1]
            bits_crop = (logits_crop.squeeze(0) >= 0.0).to(torch.uint8).cpu().numpy()
            out_bits[:, y0:y1, x0:x1] = bits_crop

    return out_bits
