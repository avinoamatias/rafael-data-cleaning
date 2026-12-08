"""Filling what no frame revealed with a single-image inpainting model.

The model itself (the images team's single-image fixer) is not ours;
this module only makes it fit the video cascade:

  1. it fills only the pixels still missing after copying from other frames and
     computing back, and only those change: the rest of the model's output is
     dropped, so outside the hole the frame stays as the earlier stages left it;
  2. with a static camera every frame has the same hole with the same surroundings.
     Running the model on each frame would invent a slightly different background
     every time (flicker), and slowly. So a fill is reused for the following frames
     while their hole is the same and the ring around it matches the frame that was
     filled: the ring test of copying from other frames (restore.temporal_fill).
     When the ring changes (someone walks past, the light changes, the camera moves)
     the model runs again.

Interface expected from the model: a callable taking (frame H,W,3 uint8 BGR, mask H,W
uint8 0/255, 255 = fill) and returning the filled frame (H,W,3 uint8 BGR).
The CLI loads it by name: --inpainter package.module:name or path/file.py:name. A class
is instantiated without arguments, and its instances are then called per frame.
"""
from __future__ import annotations

import inspect
from typing import Callable

import cv2
import numpy as np

from .framedetect import load_attribute

FrameInpainter = Callable[[np.ndarray, np.ndarray], np.ndarray]


def load_inpainter(spec: str) -> FrameInpainter:
    """'package.module:name' (or 'path/to/file.py:name') -> the callable; a class is instantiated."""
    obj = load_attribute(spec, "--inpainter")
    if inspect.isclass(obj):
        obj = obj()
    if not callable(obj):
        raise TypeError(f"--inpainter {spec!r} is not callable")
    return obj


def inpaint_frames(frames: np.ndarray, holes: np.ndarray, inpainter: FrameInpainter,
                   out: np.ndarray | None = None, reuse: bool = True, ring_px: int = 8,
                   ring_tol: float = 12.0, min_ring_px: int = 30,
                   cuts: list[int] | None = None) -> tuple[np.ndarray, int]:
    """Fill holes[t] in every frame with `inpainter`. Returns (frames, number of model runs).

    Writes into `out` if given (it may be `frames` itself), else into a copy; only pixels
    in `holes` change. reuse: take the last fill for a frame with the same hole whose ring
    of `ring_px` pixels around it differs from the filled frame's by a median of at most
    `ring_tol` (the defaults of restore.temporal_fill). cuts: shot cuts (step t: between frames
    t and t+1); a fill is never reused across one.
    """
    out = frames.copy() if out is None else out
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    runs = 0
    last = None  # (hole, ring, ring pixels, filled pixels) of the frame the model filled last
    after_cut = {c + 1 for c in cuts or ()}
    for t in range(len(out)):
        if t in after_cut:
            last = None  # another shot: its background is not this one's
        hole = holes[t]
        if not hole.any():
            continue
        if last is not None and np.array_equal(hole, last[0]):
            ring = last[1]
            if np.median(np.abs(out[t][ring].astype(np.float32) - last[2]).mean(-1)) <= ring_tol:
                out[t][hole] = last[3]
                continue
        result = np.asarray(inpainter(np.ascontiguousarray(out[t]), hole.astype(np.uint8) * 255))
        if result.shape != out[t].shape or result.dtype != np.uint8:
            raise ValueError(f"the inpainter returned {result.dtype} {result.shape}, "
                             f"expected uint8 {out[t].shape}")
        runs += 1
        filled = result[hole]
        out[t][hole] = filled
        ring = (cv2.dilate(hole.astype(np.uint8), kernel) > 0) & ~hole
        last = (hole.copy(), ring, out[t][ring].astype(np.float32), filled) \
            if reuse and np.count_nonzero(ring) >= min_ring_px else None
    return out, runs
