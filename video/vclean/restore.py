"""Restoring the pixels under an overlay mask.

The cascade prefers real pixels to invented ones, because the output is used to
train models:

  1. temporal_fill  copy the hidden background from neighbouring frames in which
                    it is visible, after aligning them to this frame (camera motion).
  2. alpha          semi-transparent overlay: fit its opacity and colour from those
                    copies and compute the background back from each frame's own
                    pixels (alpha.py) - exact, and it sees moving things too.
  3. fill           invent what no frame ever revealed: OpenCV inpainting (fast,
                    blurry on big holes), ProPainter (GPU, video-aware; propainter.py)
                    or a single-image model such as LaMa (inpainter.py).

Every output pixel is labelled in a confidence map (see Confidence).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum

import cv2
import numpy as np

from .align import Aligner, warp_to
from .alpha import fit_alpha, invert_alpha
from .inpainter import FrameInpainter, inpaint_frames
from .propainter import ProPainterOptions, find_propainter, propainter_fill

FILLS = ("telea", "ns", "propainter")


class Confidence(IntEnum):
    ORIGINAL = 0      # untouched input pixel
    RESTORED = 1      # computed back exactly (alpha inversion of a semi-transparent overlay)
    COPIED = 2        # real pixel copied from another frame
    HALLUCINATED = 3  # invented by an inpainting model


# BGR colours for visualising a confidence map
CONFIDENCE_COLOURS = {
    Confidence.RESTORED: (0, 140, 255),  # orange
    Confidence.COPIED: (0, 200, 0),
    Confidence.HALLUCINATED: (0, 0, 255),
}


@dataclass
class RestoreStats:
    masked_px: int = 0
    restored_px: int = 0
    copied_px: int = 0
    hallucinated_px: int = 0
    seconds: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        total = max(self.masked_px, 1)
        timing = ", ".join(f"{k} {v:.1f}s" for k, v in self.seconds.items())
        lines = [f"masked pixels: {self.masked_px:,} | restored (alpha): "
                 f"{100 * self.restored_px / total:.1f}% | copied from other frames: "
                 f"{100 * self.copied_px / total:.1f}% | invented: "
                 f"{100 * self.hallucinated_px / total:.1f}%" + (f" | {timing}" if timing else "")]
        return "\n".join(lines + [f"note: {n}" for n in self.notes])


def _ranges(ts: list[int], offset: int = 0) -> str:
    """[3, 4, 5, 9] -> '3-6, 9-10' (each t is the step t -> t+1); `offset` is added to each."""
    parts, start = [], ts[0]
    for a, b in zip(ts, ts[1:] + [None]):
        if b != a + 1:
            parts.append(f"{start + offset}-{a + 1 + offset}")
            start = b
    return ", ".join(parts)


def _offsets(window: int):
    """1, -1, 2, -2, ...: try the nearest frames first (least change, best alignment)."""
    for d in range(1, window + 1):
        yield d
        yield -d


def _bbox(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad + 1, w), min(int(ys.max()) + pad + 1, h))


def temporal_fill(frames: np.ndarray, masks: np.ndarray, aligner: Aligner | None = None,
                  window: int = 30, votes: int = 5, ring_px: int = 8, ring_tol: float = 12.0,
                  min_ring_px: int = 30, out: np.ndarray | None = None,
                  targets: range | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fill masked pixels with real pixels from neighbouring frames.

    For each frame t, neighbours t±1, t±2, ... (up to `window`) are warped onto t.
    A warped neighbour is used only if it matches frame t on a ring of known
    pixels around the hole (rejects bad alignment, moving objects, scene cuts);
    a neighbour that cannot be checked (too little of the ring visible) is not used.
    Each hole pixel takes the median of up to `votes` valid candidates.
    Separate overlays (a logo in one corner, a timestamp in another) are handled
    one by one: small crops, and a person passing one does not block the other.

    Writes into `out` if given (else a copy of `frames`); candidates are always read from `frames`.
    targets: the frames to fill (default all); the others are only copied from.
    Returns (filled frames, bool map of pixels that were filled).
    """
    out = frames.copy() if out is None else out
    filled = np.zeros_like(masks)
    aligner = aligner or Aligner(frames, masks)
    usable = (~masks).astype(np.uint8)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))

    for t in range(len(frames)) if targets is None else targets:
        if not masks[t].any():
            continue
        # holes closer than about two rings (e.g. letters of one caption) are one region
        n, labels = cv2.connectedComponents((cv2.dilate(masks[t].astype(np.uint8), ring_kernel) > 0).astype(np.uint8))
        for k in range(1, n):
            region = masks[t] & (labels == k)
            if region.any():
                _fill_region(frames, masks, usable, aligner, t, region, out, filled, window, votes,
                             ring_kernel, ring_px, ring_tol, min_ring_px)
    return out, filled


def _fill_region(frames, masks, usable, aligner, t, region, out, filled, window, votes,
                 ring_kernel, ring_px, ring_tol, min_ring_px) -> None:
    """temporal_fill for one connected region of frame t's mask (writes into out / filled)."""
    x0, y0, x1, y1 = _bbox(region, ring_px + 2)
    hole = region[y0:y1, x0:x1]
    crop_shape = hole.shape
    target = frames[t, y0:y1, x0:x1].astype(np.float32)
    ring = (cv2.dilate(hole.astype(np.uint8), ring_kernel) > 0) & ~masks[t, y0:y1, x0:x1]

    # samples[k] holds each pixel's k-th accepted sample: at most `votes` per pixel are kept
    samples = np.full((votes, *crop_shape, 3), np.nan, np.float32)
    count = np.zeros(crop_shape, np.int32)
    for d in _offsets(window):
        s = t + d
        if not 0 <= s < len(frames):
            continue
        h = aligner.homography(s, t)
        if h is None:
            continue
        # usable = inside the neighbour's frame and not overlay there
        valid = warp_to(usable[s], h, crop_shape, (x0, y0), nearest=True) > 0
        use = valid & hole & (count < votes)
        if not use.any():
            continue  # this neighbour hides the same pixels (e.g. camera did not move), or all have votes
        check = ring & valid
        if np.count_nonzero(check) < min_ring_px:
            continue  # cannot verify this neighbour here: do not trust it
        warped = warp_to(frames[s], h, crop_shape, (x0, y0))
        on_ring, ref = warped[check].astype(np.float32), target[check]
        # exposure may differ between frames: match per-channel gain on the ring
        gain = np.clip((ref.mean(0) + 1) / (on_ring.mean(0) + 1), 0.8, 1.25)
        err = np.median(np.abs(on_ring * gain - ref).mean(-1))
        if err > ring_tol:
            continue

        ys, xs = np.nonzero(use)
        samples[count[ys, xs], ys, xs] = warped[ys, xs].astype(np.float32) * gain
        count += use
        if (count[hole] >= votes).all():
            break

    got = hole & (count > 0)
    if not got.any():
        return
    # median of each pixel's samples (count of them, 1..votes): NaNs sort last
    ranked = np.sort(samples[:, got], axis=0)  # (votes, n, 3)
    n = count[got]
    idx = np.arange(len(n))
    median = (ranked[(n - 1) // 2, idx] + ranked[n // 2, idx]) / 2
    crop = out[t, y0:y1, x0:x1]
    crop[got] = np.clip(np.rint(median), 0, 255).astype(np.uint8)
    filled[t, y0:y1, x0:x1] |= got


def inpaint_spatial(frames: np.ndarray, masks: np.ndarray, radius: int = 5,
                    method: str = "telea", out: np.ndarray | None = None) -> np.ndarray:
    """Per-frame OpenCV inpainting. Fast, good for thin strokes; blurry for big holes.
    Writes into `out` if given (it may be `frames` itself), else into a copy."""
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    out = frames.copy() if out is None else out
    for t in range(len(frames)):
        if masks[t].any():
            out[t] = cv2.inpaint(frames[t], masks[t].astype(np.uint8) * 255, radius, flag)
    return out


def restore(frames: np.ndarray, masks: np.ndarray, method: str = "temporal", window: int = 30,
            fill: str = "telea", propainter: ProPainterOptions | None = None, alpha: bool = True,
            targets: range | None = None, first_frame: int = 0,
            aligner: Aligner | None = None, inpainter: FrameInpainter | None = None,
            ) -> tuple[np.ndarray, np.ndarray, RestoreStats]:
    """Run the cascade.

    method: 'temporal' = copy from aligned frames, then `fill` the rest;
            'spatial'  = `fill` everything (e.g. ProPainter alone, as a baseline).
    alpha:  with 'temporal', undo semi-transparent overlays where their opacity can
            be fitted (pixels marked RESTORED; they replace copies there).
    fill:   'telea' / 'ns' (OpenCV) or 'propainter'. Pixels it fills are marked
            HALLUCINATED: ProPainter also propagates real pixels, but does not say which.
    targets: the frames to restore (default all). The others only serve as sources,
            e.g. the context frames around a chunk (stream.py); they are returned as they are.
    first_frame: number of frames[0] in the whole video (a chunk of it), for the notes.
    aligner: an Aligner(frames, masks) to use, e.g. one given the steps a chunk shares with the
            previous one (default: a new one).
    inpainter: a single-image model (frame, mask) -> frame that fills instead of OpenCV
            (inpainter.py). Not together with fill='propainter'. Marked HALLUCINATED too.
    Returns (restored frames, confidence map, stats of the target frames).
    """
    if fill not in FILLS:
        raise ValueError(f"unknown fill {fill!r}, expected one of {FILLS}")
    if fill == "propainter":
        if inpainter is not None:
            raise ValueError("fill='propainter' and an inpainter: choose one")
        propainter = propainter or ProPainterOptions()
        find_propainter(propainter.directory)  # fail before the slow part
    targets = range(len(frames)) if targets is None else targets
    sel = slice(targets.start, targets.stop)
    stats = RestoreStats(masked_px=int(masks[sel].sum()))
    confidence = np.zeros(masks.shape, np.uint8)
    out = frames.copy()  # the only full copy: every stage below writes into it

    if method == "temporal":
        start = time.time()
        aligner = aligner or Aligner(frames, masks)
        aligner.prepare()
        stats.seconds["align"] = time.time() - start
        failed = [t for t in aligner.failed_steps() if t in targets]
        if failed:
            stats.notes.append(f"camera motion not found between frames {_ranges(failed, first_frame)} "
                               "(scene cut or blank frame): no copying across them")
        start = time.time()
        _, filled = temporal_fill(frames, masks, aligner=aligner, window=window, out=out, targets=targets)
        del aligner
        stats.seconds["temporal"] = time.time() - start
        confidence[filled] = Confidence.COPIED
        if alpha and filled[sel].any():
            start = time.time()
            fit = fit_alpha(frames[sel], masks[sel], out[sel], filled[sel])
            if fit is not None and fit.ok.any():
                # restored pixels replace the copies there: computed from the frame's own pixel
                _, restored = invert_alpha(frames[sel], masks[sel], fit, out=out[sel])
                confidence[sel][restored] = Confidence.RESTORED
                stats.notes.append(f"semi-transparent overlay: opacity fitted at {int(fit.ok.sum()):,} pixels "
                                   f"(median alpha {np.median(1 - fit.a[fit.ok]):.2f})")
            stats.seconds["alpha"] = time.time() - start
        del filled
        stats.restored_px = int(np.count_nonzero(confidence[sel] == Confidence.RESTORED))
        stats.copied_px = int(np.count_nonzero(confidence[sel] == Confidence.COPIED))
    elif method != "spatial":
        raise ValueError(f"unknown method {method!r}")

    # still to fill; outside the targets that is the whole overlay
    remaining = masks & (confidence == Confidence.ORIGINAL)
    hole = remaining[sel]
    if hole.any():
        start = time.time()
        stage = "inpainter" if inpainter is not None else fill
        if inpainter is not None:
            _, runs = inpaint_frames(out[sel], hole, inpainter, out=out[sel])
            n = int(np.count_nonzero(hole.any(axis=(1, 2))))
            stats.notes.append(f"inpainter: {runs} model runs for {n} frames with pixels left to fill "
                               "(the others reuse a fill: same hole, same surroundings)")
        elif fill == "propainter":
            # neighbouring frames help ProPainter; their overlay stays marked, so it is not copied in
            lo, hi = max(sel.start - propainter.context, 0), min(sel.stop + propainter.context, len(frames))
            done = propainter_fill(out[lo:hi], remaining[lo:hi], propainter)
            out[sel][hole] = done[sel.start - lo:sel.stop - lo][hole]
        else:
            inpaint_spatial(out[sel], hole, method=fill, out=out[sel])
        confidence[sel][hole] = Confidence.HALLUCINATED
        stats.hallucinated_px = int(hole.sum())
        stats.seconds[stage] = time.time() - start

    return out, confidence, stats


def visualise_confidence(frames: np.ndarray, confidence: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Tint restored pixels: green = copied, orange = restored, red = invented."""
    vis = frames.copy()
    for code, colour in CONFIDENCE_COLOURS.items():
        sel = confidence == code
        tinted = (1 - alpha) * vis[sel].astype(np.float32) + alpha * np.array(colour, np.float32)
        vis[sel] = tinted.astype(np.uint8)
    return vis
