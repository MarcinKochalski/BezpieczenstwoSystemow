"""
Warstwa zaklocen JPEG w stylu MBRS (Jia et al., ACM MM 2021 - arXiv:2108.08211):
  - DiffJPEG: w pelni rozniczkowalna aproksymacja kompresji JPEG w czystym PyTorchu
    (RGB -> YCbCr -> podprobkowanie 4:2:0 -> bloki 8x8 -> DCT -> kwantyzacja q ->
     gladkie zaokraglenie -> IDCT -> upsampling -> YCbCr -> RGB).
  - real_jpeg_ste(): prawdziwa kompresja Pillow JPEG w forward pass + gradient
    przechodzacy przez DiffJPEG w backward pass (Straight-Through Estimator).
  - MBRSNoiseLayer: w kolejnych mini-batchach losowo przeplata:
      * Identity (tylko kwantyzacja 8-bit PNG)
      * DiffJPEG (symulowany JPEG, q w [80, 90])
      * Real JPEG (prawdziwy Pillow JPEG q=85 + gradient z DiffJPEG)
"""

from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from stego_ml.models import quantize_8bit_ste

# Standardowe tabele kwantyzacji ITU-T T.81 (JPEG Annex K)
_BASE_Q_Y = torch.tensor(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=torch.float32,
)

_BASE_Q_C = torch.tensor(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=torch.float32,
)


def _build_dct_matrix(n: int = 8) -> torch.Tensor:
    """Ortonormalna macierz 1D DCT-II rozmiaru 8x8."""
    c = torch.zeros((n, n), dtype=torch.float32)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            c[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return c


def _scale_q_table(base_table: torch.Tensor, quality: int) -> torch.Tensor:
    q = max(1, min(100, int(quality)))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    return torch.floor((base_table * scale + 50.0) / 100.0).clamp(1.0, 255.0)


def _diff_round(x: torch.Tensor) -> torch.Tensor:
    """
    Rozniczkowalne zaokraglenie (Shin & Song, 2017 - DiffJPEG):
    w punktach calkowitych daje dokladna wartosc, a poch. = 3*(x - round(x))^2
    tlumi gradient dla malych wspolczynnikow wycinanych przez kwantyzacje JPEG.
    """
    r = torch.round(x)
    return r + (x - r) ** 3


class DiffJPEG(nn.Module):
    """Rozniczkowalna aproksymacja JPEG (4:2:0, DCT 8x8) dzialajaca na tensorach [-1, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("dct_mat", _build_dct_matrix(8))
        self.register_buffer("q_y_base", _BASE_Q_Y)
        self.register_buffer("q_c_base", _BASE_Q_C)

    def _dct_quant_idct(self, ch: torch.Tensor, q_table: torch.Tensor) -> torch.Tensor:
        # ch: (B, 1, H, W) w [0, 255], H i W podzielne przez 8
        b, _, h, w = ch.shape
        x = ch.squeeze(1) - 128.0  # (B, H, W)
        # Podzial na bloki 8x8 -> (B, H//8, W//8, 8, 8)
        blocks = x.view(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4).contiguous()
        c = self.dct_mat
        # 2D DCT: C @ block @ C^T
        dct = torch.matmul(torch.matmul(c, blocks), c.t())
        # Kwantyzacja + rozniczkowalne zaokraglenie + dekwantyzacja
        q = q_table.view(1, 1, 1, 8, 8)
        dct_q = _diff_round(dct / q) * q
        # 2D IDCT: C^T @ block @ C
        idct = torch.matmul(torch.matmul(c.t(), dct_q), c)
        out = idct.permute(0, 1, 3, 2, 4).contiguous().view(b, 1, h, w) + 128.0
        return out

    def forward(self, x: torch.Tensor, quality: int = 85) -> torch.Tensor:
        # x: (B, 3, H, W) w [-1, 1]; wymiary padujemy do wielokrotnosci 16 jesli trzeba
        _, _, h, w = x.shape
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        x255 = (x.clamp(-1.0, 1.0) + 1.0) * 127.5
        r, g, b_ch = x255[:, 0:1], x255[:, 1:2], x255[:, 2:3]

        # RGB -> YCbCr (ITU-R BT.601)
        y = 0.299 * r + 0.587 * g + 0.114 * b_ch
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b_ch + 128.0
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b_ch + 128.0

        # Podprobkowanie chrominancji 4:2:0 (domyslne w Pillow)
        cb_sub = F.avg_pool2d(cb, kernel_size=2, stride=2)
        cr_sub = F.avg_pool2d(cr, kernel_size=2, stride=2)

        q_y = _scale_q_table(self.q_y_base, quality)
        q_c = _scale_q_table(self.q_c_base, quality)

        y_rec = self._dct_quant_idct(y, q_y)
        cb_rec = F.interpolate(self._dct_quant_idct(cb_sub, q_c), scale_factor=2, mode="bilinear", align_corners=False)
        cr_rec = F.interpolate(self._dct_quant_idct(cr_sub, q_c), scale_factor=2, mode="bilinear", align_corners=False)

        # YCbCr -> RGB
        cb_s = cb_rec - 128.0
        cr_s = cr_rec - 128.0
        r_out = y_rec + 1.402 * cr_s
        g_out = y_rec - 0.344136 * cb_s - 0.714136 * cr_s
        b_out = y_rec + 1.772 * cb_s

        rgb_out = torch.cat([r_out, g_out, b_out], dim=1).clamp(0.0, 255.0)
        out = rgb_out / 127.5 - 1.0
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out


@torch.no_grad()
def apply_real_jpeg_batch(x: torch.Tensor, quality: int = 85) -> torch.Tensor:
    """Przepuszcza batch tensorow (B, 3, H, W) w [-1, 1] przez prawdziwy Pillow JPEG."""
    arr = ((x.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    out_list = []
    for img_np in arr:
        buf = io.BytesIO()
        Image.fromarray(img_np, mode="RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        reloaded = np.array(Image.open(buf).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        out_list.append(reloaded)
    out_np = np.stack(out_list, axis=0)
    return torch.from_numpy(out_np).permute(0, 3, 1, 2).to(device=x.device, dtype=x.dtype)


class MBRSNoiseLayer(nn.Module):
    """
    Warstwa zaklocen MBRS (Mini-Batch of Real and Simulated JPEG):
    W kazdym kroku losuje jeden z 3 kanalow dla calego mini-batcha:
      - 'identity'  (p_identity):  tylko kwantyzacja 8-bit PNG (quantize_8bit_ste)
      - 'diff_jpeg' (p_diff_jpeg): rozniczkowalny DiffJPEG (q w [q_min, q_max])
      - 'real_jpeg' (reszta):      prawdziwy Pillow JPEG w forward + gradient z DiffJPEG (STE)
    """

    def __init__(
        self,
        p_identity: float = 0.20,
        p_diff_jpeg: float = 0.45,
        q_min: int = 80,
        q_max: int = 90,
        real_quality: int = 85,
    ) -> None:
        super().__init__()
        self.diff_jpeg = DiffJPEG()
        self.p_identity = p_identity
        self.p_diff_jpeg = p_diff_jpeg
        self.q_min = q_min
        self.q_max = q_max
        self.real_quality = real_quality

    def forward(self, stego_raw: torch.Tensor, mode: str | None = None) -> tuple[torch.Tensor, str]:
        if mode is None:
            r = float(torch.rand(1).item())
            if r < self.p_identity:
                mode = "identity"
            elif r < self.p_identity + self.p_diff_jpeg:
                mode = "diff_jpeg"
            else:
                mode = "real_jpeg"

        if mode == "identity":
            return quantize_8bit_ste(stego_raw), "identity"

        if mode == "diff_jpeg":
            q = int(torch.randint(self.q_min, self.q_max + 1, (1,)).item())
            return self.diff_jpeg(stego_raw, quality=q), "diff_jpeg"

        # 'real_jpeg': forward z prawdziwego Pillow JPEG, backward przez DiffJPEG (STE)
        q = self.real_quality
        sim = self.diff_jpeg(stego_raw, quality=q)
        real = apply_real_jpeg_batch(stego_raw, quality=q)
        return sim + (real - sim).detach(), "real_jpeg"
