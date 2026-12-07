"""Undoing a semi-transparent overlay exactly (inverse alpha blending).

A semi-transparent watermark is blended into every frame:

    I_t = alpha * W + (1 - alpha) * B_t        (per pixel; alpha and W fixed over time)

so the background is still there, only scaled and shifted, and it can be computed
back instead of invented:  B_t = (I_t - alpha * W) / (1 - alpha).

alpha and W are unknown. Dekel et al. (CVPR 2017) estimate them from many images
carrying the same watermark; in a video with camera motion we have something
better: copying from aligned frames (restore.temporal_fill) already gives samples
of the true background B_t at overlay pixels. Per pixel, I_t is then a straight
line in B_t, I = a * B + c with a = 1 - alpha, c = alpha * W, and a least-squares
fit over the frames gives a and c.

Why bother when copying already worked: inversion uses the frame's own pixels, so
it is exact where copying blurs (interpolation, small misalignment) and it also
recovers what copying cannot, e.g. a person walking behind the watermark.

Limits: needs a static overlay, background that changes under it (camera motion),
and a transparent enough overlay - dividing by a amplifies noise by 1/a, so
nearly opaque pixels (alpha > alpha_max) are left to copying/inpainting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AlphaFit:
    pixels: np.ndarray  # (N, 2) int row, col of the fitted overlay pixels
    a: np.ndarray       # (N,) 1 - alpha
    c: np.ndarray       # (N, 3) alpha * W (BGR)
    ok: np.ndarray      # (N,) bool: fit trusted, invert this pixel
    rms: np.ndarray     # (N,) fit residual (grey levels)

    def alpha_map(self, shape: tuple[int, int]) -> np.ndarray:
        """Estimated opacity as an image (NaN where not fitted), for inspection."""
        out = np.full(shape, np.nan, np.float32)
        out[self.pixels[:, 0], self.pixels[:, 1]] = np.where(self.ok, 1 - self.a, np.nan)
        return out


def fit_alpha(frames: np.ndarray, masks: np.ndarray, background: np.ndarray, known: np.ndarray,
              static_frac: float = 0.9, min_samples: int = 8, min_spread: float = 8.0,
              alpha_max: float = 0.7, max_rms: float = 6.0) -> AlphaFit | None:
    """Fit I = a * B + c per overlay pixel.

    frames      the dirty frames (T,H,W,3)
    masks       overlay masks (T,H,W)
    background  frames with background samples at `known` pixels (output of temporal_fill)
    known       (T,H,W) bool: where `background` holds a real background sample
    Only pixels inside the mask in >= static_frac of the frames are fitted (static overlay).
    A pixel is trusted if it has >= min_samples samples, the background under it varies
    (std >= min_spread grey levels), alpha <= alpha_max, and the line fits (rms <= max_rms).
    Returns None if there is no static overlay.
    """
    static = masks.mean(0) >= static_frac
    if not static.any():
        return None
    rows, cols = np.nonzero(static)
    i_obs = frames[:, rows, cols].astype(np.float32)        # (T, N, 3)
    b_obs = background[:, rows, cols].astype(np.float32)    # (T, N, 3)
    use = known[:, rows, cols] & masks[:, rows, cols]       # (T, N)

    a, c, rms = _fit(i_obs, b_obs, use)
    # one robust pass: drop samples far off the line (bad copies, moving objects), refit
    resid = np.abs(i_obs - (a[None, :, None] * b_obs + c[None])).mean(-1)
    limit = np.maximum(3 * np.nanmedian(np.where(use, resid, np.nan), axis=0), 3.0)
    use &= resid <= limit[None]
    a, c, rms = _fit(i_obs, b_obs, use)

    n = use.sum(0)
    w = use[..., None]
    mean_b = (b_obs * w).sum(0) / np.maximum(n, 1)[:, None]
    spread = np.sqrt((((b_obs - mean_b) ** 2) * w).sum(0).mean(-1) / np.maximum(n, 1))
    ok = ((n >= min_samples) & (spread >= min_spread) & (a >= 1 - alpha_max) & (a <= 1.1)
          & (rms <= max_rms) & np.isfinite(a))
    a = np.clip(a, 1e-3, 1.0)  # alpha < 0 is noise on pure background: treat as alpha = 0
    return AlphaFit(np.stack([rows, cols], 1), a, c, ok, rms)


def invert_alpha(frames: np.ndarray, masks: np.ndarray, fit: AlphaFit) -> tuple[np.ndarray, np.ndarray]:
    """B_t = (I_t - c) / a at the trusted pixels, in every frame where they are masked.

    Returns (frames with those pixels restored, bool map of restored pixels).
    """
    out = frames.copy()
    restored = np.zeros(masks.shape, bool)
    rows, cols = fit.pixels[fit.ok, 0], fit.pixels[fit.ok, 1]
    if not len(rows):
        return out, restored
    a, c = fit.a[fit.ok], fit.c[fit.ok]
    i_obs = frames[:, rows, cols].astype(np.float32)
    b = (i_obs - c[None]) / a[None, :, None]
    sel = masks[:, rows, cols]  # (T, N)
    t_idx, n_idx = np.nonzero(sel)
    out[t_idx, rows[n_idx], cols[n_idx]] = np.clip(np.rint(b[t_idx, n_idx]), 0, 255).astype(np.uint8)
    restored[t_idx, rows[n_idx], cols[n_idx]] = True
    return out, restored


def _fit(i_obs: np.ndarray, b_obs: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares I = a*B + c: one a per pixel (alpha is shared by the colour channels),
    one c per pixel and channel. Returns (a (N,), c (N,3), rms (N,))."""
    w = use[..., None].astype(np.float32)
    n = np.maximum(use.sum(0), 1)[:, None]
    mean_b = (b_obs * w).sum(0) / n
    mean_i = (i_obs * w).sum(0) / n
    db, di = (b_obs - mean_b) * w, (i_obs - mean_i) * w
    var = (db * db).sum((0, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (db * di).sum((0, 2)) / var
    c = mean_i - a[:, None] * mean_b
    resid = (i_obs - (a[None, :, None] * b_obs + c[None])) * w
    rms = np.sqrt((resid ** 2).sum((0, 2)) / (3 * n[:, 0]))
    return a, c, rms
