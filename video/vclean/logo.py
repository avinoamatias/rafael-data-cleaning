"""A known logo: find it in the video, and compute the background back under it.

Frozen, not wired into clean.py: see video/STATUS.md, task 6א, for why.

When the user has the logo itself (a PNG, ideally with transparency), two things that
otherwise need camera motion work on a static camera too:

  1. locate it: normalised cross-correlation of edge maps, the logo's outline against the
     edges of the median frame, over scales (and optionally angles). A semi-transparent
     logo keeps its edges, only weaker, so edges match where colours do not. With camera
     motion the scene blurs in the median and the overlay stays sharp.
  2. undo it: a logo is blended as  I = (1 - a0*m) * B + a0*m * W,  with its colour W and
     coverage m (anti-aliased edges, from the PNG's alpha) known and one unknown opacity a0.
     The right a0 is the one after which the logo's edges are gone from
     B = (I - a0*m*W) / (1 - a0*m). One number for the whole logo, so a single (median)
     frame is enough; alpha.py needs the background to change under the overlay.

Outside the logo's coverage nothing was blended (m = 0, B = I), so a mask grown for safety
costs nothing there.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Logo:
    colour: np.ndarray  # (h, w, 3) float32 BGR
    cover: np.ndarray   # (h, w) float32 in [0, 1]: how much of each pixel the logo covers


@dataclass
class LogoFit:
    x: float             # top-left of the (scaled, rotated) logo in the frame
    y: float
    scale: float
    angle: float         # degrees, counter-clockwise
    score: float         # edge correlation of the match, -1..1
    colour: np.ndarray   # (H, W, 3) float32: the logo's colour placed in the frame
    cover: np.ndarray    # (H, W) float32: its coverage placed in the frame
    opacity: float = 0.0  # a0, from fit_opacity

    def mask(self, dilate_px: int = 2) -> np.ndarray:
        """Pixels the logo touches, grown by dilate_px (bool, H x W)."""
        m = (self.cover > 0.02).astype(np.uint8)
        if dilate_px:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2))
        return m > 0


def read_logo(path: str | Path) -> Logo:
    """A logo image: with an alpha channel its coverage comes from it, else it is a full rectangle."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read the logo {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8)
    cover = img[..., 3].astype(np.float32) / 255 if img.shape[2] == 4 else np.ones(img.shape[:2], np.float32)
    return Logo(img[..., :3].astype(np.float32), cover)


def _transform(shape: tuple[int, int], scale: float, angle: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Affine map from logo pixels to a canvas that holds the scaled, rotated logo; and the canvas (h, w)."""
    h, w = shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ m.T
    lo, hi = corners.min(0), corners.max(0)
    m[:, 2] -= lo
    return m, (int(np.ceil(hi[1] - lo[1])), int(np.ceil(hi[0] - lo[0])))


def _edges(grey: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _gradient(grey: np.ndarray, blur: float) -> np.ndarray:
    """Signed gradient (H, W, 2), smoothed: a logo lighter (darker) than the scene behind it gives
    gradients along its outline that all point the same way; texture points every way."""
    g = np.dstack([cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)])
    return cv2.GaussianBlur(g, (0, 0), blur) if blur else g


def median_frame(frames: np.ndarray, samples: int = 25) -> np.ndarray:
    """Median of up to `samples` evenly spaced frames (float32): the scene blurs, a fixed overlay stays."""
    idx = np.unique(np.linspace(0, len(frames) - 1, min(samples, len(frames))).round().astype(int))
    return np.median(frames[idx], axis=0).astype(np.float32)


def _search(target: np.ndarray, colour_sign: float, cover: np.ndarray, scales, angles, blur: float):
    """Best (score, x, y, scale, angle) of the logo's signed gradient against `target` (same blur).
    colour_sign: +1 the logo is lighter than the scene, -1 darker."""
    H, W = target.shape[:2]
    best = (-2.0, 0, 0, 1.0, 0.0)
    for scale in scales:
        for angle in angles:
            m, (th, tw) = _transform(cover.shape, scale, angle)
            if th >= H or tw >= W or min(th, tw) < 8:
                continue
            template = colour_sign * _gradient(cv2.warpAffine(cover, m, (tw, th), flags=cv2.INTER_LINEAR), blur)
            if template.std() < 1e-6:
                continue
            res = cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score > best[0]:
                best = (float(score), x, y, float(scale), float(angle))
    return best


def locate_logo(frames: np.ndarray, logo: Logo, scales=None, angles=(0.0,)) -> LogoFit:
    """Where the logo is: best correlation of signed gradients over `scales` (default 0.5-2)
    and `angles` (degrees), for a logo lighter and darker than the scene.

    Coarse to fine: logo edges are thin, so a scale between two tried ones correlates badly.
    The coarse pass compares smoothed gradients (tolerant to a few % of scale); the fine
    pass tries scales within +-6% (and angles within +-2 degrees) of its best.
    """
    scales = np.geomspace(0.5, 2.0, 15) if scales is None else np.asarray(scales, float)
    angles = np.asarray(angles, float)
    grey = cv2.cvtColor(median_frame(frames), cv2.COLOR_BGR2GRAY)
    H, W = grey.shape
    coarse_target = _gradient(grey, 2.0)
    coarse = max(_search(coarse_target, sign, logo.cover, scales, angles, 2.0) + (sign,) for sign in (1.0, -1.0))
    if coarse[0] < -1:
        raise ValueError("the logo is larger than the frame at every scale tried")
    _, _, _, s0, a0, sign = coarse
    fine_angles = a0 + np.arange(-2, 2.01, 0.5) if len(angles) > 1 else [a0]
    score, x, y, scale, angle = _search(_gradient(grey, 0.7), sign, logo.cover,
                                        s0 * np.arange(0.94, 1.061, 0.01), fine_angles, 0.7)
    m, _ = _transform(logo.cover.shape, scale, angle)
    m[:, 2] += (x, y)
    cover = cv2.warpAffine(logo.cover, m, (W, H), flags=cv2.INTER_LINEAR)
    colour = cv2.warpAffine(logo.colour, m, (W, H), flags=cv2.INTER_LINEAR)
    return LogoFit(x, y, scale, angle, score, colour, np.clip(cover, 0, 1))


def fit_opacity(frames: np.ndarray, fit: LogoFit, candidates=None) -> float:
    """The logo's opacity a0: the one after which its edges are gone from the computed background."""
    candidates = np.arange(0.02, 0.91, 0.01) if candidates is None else candidates
    ys, xs = np.nonzero(fit.cover > 0.02)
    y0, y1, x0, x1 = max(ys.min() - 3, 0), ys.max() + 4, max(xs.min() - 3, 0), xs.max() + 4
    img = median_frame(frames)[y0:y1, x0:x1]
    cover, colour = fit.cover[y0:y1, x0:x1, None], fit.colour[y0:y1, x0:x1]
    band = _edges(cover[..., 0]) > 0.1  # the logo's own edges
    energy = []
    for a0 in candidates:
        a = np.float32(a0) * cover
        b = ((img - a * colour) / np.maximum(1 - a, 0.05)).astype(np.float32)
        energy.append(float(_edges(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))[band].mean()))
    fit.opacity = float(candidates[int(np.argmin(energy))])
    return fit.opacity


def invert_logo(frames: np.ndarray, where: np.ndarray, fit: LogoFit, alpha_max: float = 0.7,
                out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """B = (I - a*W) / (1 - a), a = opacity * coverage, at `where` (T,H,W) pixels with a <= alpha_max.

    Writes into `out` if given (else a copy). Returns (frames, bool map of restored pixels).
    """
    out = frames.copy() if out is None else out
    a = fit.opacity * fit.cover
    usable = a <= alpha_max
    restored = where & usable[None]
    if restored.any():
        rows, cols = np.nonzero(usable & where.any(0))
        av, cv = a[rows, cols, None], fit.colour[rows, cols] * a[rows, cols, None]
        b = (frames[:, rows, cols].astype(np.float32) - cv[None]) / (1 - av[None])
        t_idx, n_idx = np.nonzero(where[:, rows, cols])
        out[t_idx, rows[n_idx], cols[n_idx]] = np.clip(np.rint(b[t_idx, n_idx]), 0, 255).astype(np.uint8)
    return out, restored
