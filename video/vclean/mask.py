"""Turning overlay scores into clean binary masks, and cleaning given masks.

A good mask is slightly too big rather than too small: an overlay pixel left
outside the mask survives into the output, while an extra background pixel
inside it is merely re-filled. So every path ends with a dilation.
"""
from __future__ import annotations

import cv2
import numpy as np


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def score_to_mask(score: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Threshold a float score map. threshold=None picks one automatically (Otsu)."""
    if threshold is not None:
        return score > threshold
    lo, hi = float(score.min()), float(score.max())
    if hi - lo < 1e-6:
        return np.zeros(score.shape, bool)
    scaled = ((score - lo) / (hi - lo) * 255).astype(np.uint8)
    _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary > 0


def fill_holes(mask: np.ndarray, max_share: float = 0.25) -> np.ndarray:
    """Fill regions fully enclosed by the mask (e.g. the inside of a detected box outline).
    A region larger than `max_share` of the frame is left: an overlay does not enclose most of
    the picture (a line along the borders would otherwise mask everything)."""
    m = mask.astype(np.uint8)
    h, w = m.shape
    flood = np.pad(m, 1)  # pad so (0,0) is guaranteed background and connected to the border
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    enclosed = (flood[1:-1, 1:-1] == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed, connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] <= max_share * h * w
    keep[0] = False
    return mask | keep[labels]


def clean_mask(mask: np.ndarray, open_px: int = 0, close_px: int = 3, min_area: int = 20,
               holes: bool = True, dilate_px: int = 4) -> np.ndarray:
    """Close gaps (e.g. inside letters), drop tiny blobs, fill holes, dilate.

    Speckles are removed by area (min_area), not by opening: an opening would also
    erase 1-2 px lines, which are overlays too.
    """
    m = mask.astype(np.uint8)
    if open_px:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(open_px))
    if close_px:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(close_px))
    if min_area:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[labels].astype(np.uint8)
    out = m > 0
    if holes:
        out = fill_holes(out)
    if dilate_px:
        out = cv2.dilate(out.astype(np.uint8), _disk(dilate_px)) > 0
    return out


def dilate_masks(masks: np.ndarray, px: int) -> np.ndarray:
    """Grow every mask by `px` pixels (covers compression halos and anti-aliasing)."""
    if px <= 0:
        return masks
    k = _disk(px)
    return np.stack([cv2.dilate(m.astype(np.uint8), k) > 0 for m in masks])


def temporal_smooth(masks: np.ndarray, radius: int = 2) -> np.ndarray:
    """Majority vote over frames t-radius..t+radius, so the mask does not flicker."""
    if radius <= 0:
        return masks
    counts = np.cumsum(np.pad(masks.astype(np.int32), ((1, 0), (0, 0), (0, 0))), axis=0)
    t = np.arange(len(masks))
    lo = np.clip(t - radius, 0, len(masks))
    hi = np.clip(t + radius + 1, 0, len(masks))
    votes = counts[hi] - counts[lo]
    return votes * 2 > (hi - lo)[:, None, None]
