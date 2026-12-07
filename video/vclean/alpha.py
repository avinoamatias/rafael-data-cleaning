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

import warnings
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
              alpha_max: float = 0.7, max_rms: float = 6.0, block: int = 16384) -> AlphaFit | None:
    """Fit I = a * B + c per overlay pixel.

    frames      the dirty frames (T,H,W,3)
    masks       overlay masks (T,H,W)
    background  frames with background samples at `known` pixels (output of temporal_fill)
    known       (T,H,W) bool: where `background` holds a real background sample
    Only pixels inside the mask in >= static_frac of the frames are fitted (static overlay).
    A pixel is trusted if it has >= min_samples samples, the background under it varies
    (std >= min_spread grey levels), alpha <= alpha_max, and the line fits (rms <= max_rms).
    Returns None if there is no static overlay. `block` bounds memory (pixels fitted at once).
    """
    static = masks.mean(0) >= static_frac
    if not static.any():
        return None
    rows, cols = np.nonzero(static)
    n_px = len(rows)
    a, c = np.zeros(n_px, np.float32), np.zeros((n_px, 3), np.float32)
    ok, rms = np.zeros(n_px, bool), np.zeros(n_px, np.float32)
    # pixel blocks: the per-sample arrays are (T, block, 3) float32, not (T, all overlay pixels, 3)
    for b0 in range(0, n_px, block):
        r, k = rows[b0:b0 + block], cols[b0:b0 + block]
        i_obs = frames[:, r, k].astype(np.float32)        # (T, N, 3)
        b_obs = background[:, r, k].astype(np.float32)    # (T, N, 3)
        use = known[:, r, k] & masks[:, r, k]             # (T, N)

        aa, cc, _ = _fit(i_obs, b_obs, use)
        # one robust pass: drop samples far off the line (bad copies, moving objects), refit
        resid = np.abs(i_obs - (aa[None, :, None] * b_obs + cc[None])).mean(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN = pixel without samples
            limit = np.maximum(3 * np.nanmedian(np.where(use, resid, np.nan), axis=0), 3.0)
        use &= resid <= limit[None]
        aa, cc, rr = _fit(i_obs, b_obs, use)

        n = use.sum(0)
        w = use[..., None]
        mean_b = (b_obs * w).sum(0) / np.maximum(n, 1)[:, None]
        spread = np.sqrt((((b_obs - mean_b) ** 2) * w).sum(0).mean(-1) / np.maximum(n, 1))
        ok[b0:b0 + block] = ((n >= min_samples) & (spread >= min_spread) & (aa >= 1 - alpha_max)
                             & (aa <= 1.1) & (rr <= max_rms) & np.isfinite(aa))
        a[b0:b0 + block], c[b0:b0 + block], rms[b0:b0 + block] = aa, cc, rr
    a = np.clip(a, 1e-3, 1.0)  # alpha < 0 is noise on pure background: treat as alpha = 0
    return AlphaFit(np.stack([rows, cols], 1), a, c, ok, rms)


def invert_alpha(frames: np.ndarray, masks: np.ndarray, fit: AlphaFit, out: np.ndarray | None = None,
                 block: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """B_t = (I_t - c) / a at the trusted pixels, in every frame where they are masked.

    Writes into `out` if given (else a copy of `frames`).
    Returns (frames with those pixels restored, bool map of restored pixels).
    """
    out = frames.copy() if out is None else out
    restored = np.zeros(masks.shape, bool)
    rows, cols = fit.pixels[fit.ok, 0], fit.pixels[fit.ok, 1]
    a, c = fit.a[fit.ok], fit.c[fit.ok]
    for b0 in range(0, len(rows), block):
        r, k = rows[b0:b0 + block], cols[b0:b0 + block]
        b = (frames[:, r, k].astype(np.float32) - c[None, b0:b0 + block]) / a[None, b0:b0 + block, None]
        t_idx, n_idx = np.nonzero(masks[:, r, k])  # (T, N): frames where the pixel is masked
        out[t_idx, r[n_idx], k[n_idx]] = np.clip(np.rint(b[t_idx, n_idx]), 0, 255).astype(np.uint8)
        restored[t_idx, r[n_idx], k[n_idx]] = True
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
