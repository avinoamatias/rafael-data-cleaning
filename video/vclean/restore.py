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
                    or a single-image inpainting model (inpainter.py).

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
from .inpainter import FrameInpainter, inpaint_frames, load_inpainter
from .mask_repair_fill import CLASS_FOR_CATEGORY
from .propainter import ProPainterOptions, find_propainter, propainter_fill

FILLS = ("team", "telea", "ns", "propainter")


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


def temporal_fill(frames: np.ndarray, masks: np.ndarray, aligner: Aligner | None = None,
                  window: int = 30, votes: int = 5, ring_px: int = 8, ring_tol: float = 12.0,
                  min_ring_px: int = 30, out: np.ndarray | None = None,
                  targets: range | None = None, source_margin: int = 0,
                  region_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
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
    source_margin: a neighbour's pixels this close to its own mask are not copied from either
    (the faint glow and soft edge of a caption that the mask does not cover); 0 = off.
    region_px: also cut each region into vertical strips this wide, each checked on its own
    part of the ring (above and below it): a caption line across a moving person is then not
    copied whole from a frame where the background matches but the person has moved; 0 = off.
    Returns (filled frames, bool map of pixels that were filled).
    """
    out = frames.copy() if out is None else out
    filled = np.zeros_like(masks)
    aligner = aligner or Aligner(frames, masks)
    if source_margin > 0:
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * source_margin + 1, 2 * source_margin + 1))
        usable = np.stack([cv2.dilate(m.astype(np.uint8), disk) == 0 for m in masks]).astype(np.uint8)
    else:
        usable = (~masks).astype(np.uint8)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))

    for t in range(len(frames)) if targets is None else targets:
        if masks[t].any():
            _fill_frame(frames, masks, usable, aligner, t, out, filled, window, votes,
                        ring_kernel, ring_tol, min_ring_px, region_px)
    return out, filled


def _fill_frame(frames, masks, usable, aligner, t, out, filled, window, votes,
                ring_kernel, ring_tol, min_ring_px, region_px: int = 0) -> None:
    """temporal_fill for frame t (writes into out / filled).

    Each region (holes closer than about two rings, e.g. the letters of one caption) decides
    on its own whether to trust a neighbour, by its own ring, and stops once all its pixels
    have `votes` samples. All regions are checked against a neighbour together: one warp of
    the neighbour, and per-region counts over flat pixel lists. A tiled watermark has dozens
    of regions; checking them one by one cost most of the time.
    """
    hole = masks[t]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (cv2.dilate(hole.astype(np.uint8), ring_kernel) > 0).astype(np.uint8))
    # one crop around all regions
    x0, y0 = int(stats[1:, cv2.CC_STAT_LEFT].min()), int(stats[1:, cv2.CC_STAT_TOP].min())
    x1 = int((stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH]).max())
    y1 = int((stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT]).max())
    shape = (y1 - y0, x1 - x0)
    labels, hole = labels[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    if region_px > 0:  # each region cut into vertical strips, each with its own part of the ring
        strip = (np.arange(labels.shape[1]) // region_px)[None, :]
        combo = np.where(labels > 0, labels.astype(np.int64) * (int(strip.max()) + 1) + strip, 0)
        labels = np.unique(combo, return_inverse=True)[1].reshape(combo.shape)  # 0 stays 0
        n = int(labels.max()) + 1
    # a region = the hole pixels of one component; its ring = the rest of the component
    # (the component is exactly the hole region grown by the ring kernel)
    hpix = np.flatnonzero(hole)  # flat indices into the crop
    hlab = labels.ravel()[hpix]
    rpix = np.flatnonzero((labels > 0) & ~hole)
    rlab = labels.ravel()[rpix]
    ref_ring = frames[t, y0:y1, x0:x1].reshape(-1, 3)[rpix].astype(np.float32)

    count = np.zeros(len(hpix), np.int32)
    # samples[k, i]: the k-th accepted sample of hole pixel i (at most `votes` are kept)
    samples = np.full((votes, len(hpix), 3), np.nan, np.float32)
    pending = np.arange(len(hpix))  # hole pixels with fewer than `votes` samples
    for d in _offsets(window):
        s = t + d
        if not 0 <= s < len(frames):
            continue
        h = aligner.homography(s, t)
        if h is None:
            continue
        # usable = inside the neighbour's frame and not overlay there
        valid = warp_to(usable[s], h, shape, (x0, y0), nearest=True).ravel() > 0
        use = pending[valid[hpix[pending]]]
        has_use = np.bincount(hlab[use], minlength=n) > 0
        if not has_use.any():
            continue  # this neighbour hides the same pixels (e.g. camera did not move)
        ring = np.flatnonzero(has_use[rlab])
        ring = ring[valid[rpix[ring]]]
        # a region that cannot be verified here (too little of its ring visible) does not trust it
        k = np.bincount(rlab[ring], minlength=n)
        checkable = has_use & (k >= min_ring_px)
        if not checkable.any():
            continue
        ring = ring[checkable[rlab[ring]]]
        warped = warp_to(frames[s], h, shape, (x0, y0)).reshape(-1, 3)
        on_ring, ref, lab = warped[rpix[ring]].astype(np.float32), ref_ring[ring], rlab[ring]
        # exposure may differ between frames: match per-channel gain on each region's ring
        kk = np.maximum(k, 1)[:, None]
        mean_on = np.stack([np.bincount(lab, on_ring[:, c], n) for c in range(3)], 1) / kk
        mean_ref = np.stack([np.bincount(lab, ref[:, c], n) for c in range(3)], 1) / kk
        gain = np.clip((mean_ref + 1) / (mean_on + 1), 0.8, 1.25).astype(np.float32)
        err = np.abs(on_ring * gain[lab] - ref).mean(-1)
        # median error on the ring <= ring_tol, as a count: more than half of it within ring_tol
        within = np.bincount(lab, err <= ring_tol, n)
        accept = checkable & (2 * within > k)

        use = use[accept[hlab[use]]]
        if not len(use):
            continue
        samples[count[use], use] = warped[hpix[use]].astype(np.float32) * gain[hlab[use]]
        count[use] += 1
        pending = pending[count[pending] < votes]
        if not len(pending):
            break

    got = count > 0
    if not got.any():
        return
    # median of each pixel's samples (count of them, 1..votes): NaNs sort last
    ranked = np.sort(samples[:, got], axis=0)  # (votes, m, 3)
    c = count[got]
    idx = np.arange(len(c))
    median = (ranked[(c - 1) // 2, idx] + ranked[c // 2, idx]) / 2
    ys, xs = np.divmod(hpix[got], shape[1])
    out[t, ys + y0, xs + x0] = np.clip(np.rint(median), 0, 255).astype(np.uint8)
    filled[t, ys + y0, xs + x0] = True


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
            fill: str = "team", propainter: ProPainterOptions | None = None, alpha: bool = True,
            targets: range | None = None, first_frame: int = 0,
            aligner: Aligner | None = None, inpainter: FrameInpainter | None = None, category: str | None = None,
            cuts: list[int] | None = None, source_margin: int = 0,
            region_px: int = 0) -> tuple[np.ndarray, np.ndarray, RestoreStats]:
    """Run the cascade.

    method: 'temporal' = copy from aligned frames, then `fill` the rest;
            'spatial'  = `fill` everything (e.g. ProPainter alone, as a baseline).
    alpha:  with 'temporal', undo semi-transparent overlays where their opacity can
            be fitted (pixels marked RESTORED; they replace copies there).
    fill:   'team' uses the images team's fixer for category ('big', 'text', 'watermark').
            Explicit alternatives are 'telea' / 'ns' (OpenCV) or 'propainter'. Filled pixels are marked
            HALLUCINATED: ProPainter also propagates real pixels, but does not say which.
    targets: the frames to restore (default all). The others only serve as sources,
            e.g. the context frames around a chunk (stream.py); they are returned as they are.
    first_frame: number of frames[0] in the whole video (a chunk of it), for the notes.
    aligner: an Aligner(frames, masks) to use, e.g. one given the steps a chunk shares with the
            previous one (default: a new one).
    inpainter: a single-image model (frame, mask) -> frame that fills instead of OpenCV
            (inpainter.py). Not together with fill='propainter'. Marked HALLUCINATED too.
    cuts:   shot cuts (step t: between frames t and t+1, shots.find_cuts) that no stage may cross:
            no aligning or copying (a given aligner must already have None steps there), no
            reuse of a fill, no ProPainter run across them. None or [] = one shot (unchanged).
    source_margin: copy nothing from a neighbour's pixels this close to its own mask (temporal_fill).
    region_px: check copies per vertical strip of this width (temporal_fill); 0 = per region.
    Returns (restored frames, confidence map, stats of the target frames).
    """
    if fill not in FILLS:
        raise ValueError(f"unknown fill {fill!r}, expected one of {FILLS}")
    if fill == "team" and inpainter is None and category not in (None, *CLASS_FOR_CATEGORY):
        raise ValueError(f"unknown overlay category {category!r}, expected one of {tuple(CLASS_FOR_CATEGORY)}")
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

    cuts = sorted(set(cuts or []))
    if method == "temporal":
        start = time.time()
        aligner = aligner or Aligner(frames, masks, steps=dict.fromkeys(cuts) if cuts else None)
        aligner.prepare()
        stats.seconds["align"] = time.time() - start
        if not set(cuts) <= set(aligner.failed_steps()):
            raise ValueError("the aligner must have no step across a shot cut (Aligner(..., steps={cut: None}))")
        failed = [t for t in aligner.failed_steps() if t in targets and t not in cuts]
        shown = [t for t in cuts if t in targets]
        if shown:
            stats.notes.append(f"shot cuts after frames {', '.join(str(t + first_frame) for t in shown)}: "
                               "nothing is aligned, copied or reused across them")
        if failed:
            stats.notes.append(f"camera motion not found between frames {_ranges(failed, first_frame)} "
                               "(scene cut or blank frame): no copying across them")
        start = time.time()
        _, filled = temporal_fill(frames, masks, aligner=aligner, window=window, out=out, targets=targets,
                                  source_margin=source_margin, region_px=region_px)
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
        if fill == "team" and inpainter is None:
            if category is None:
                raise ValueError("fill='team' needs the type of dirt: category='text', 'big' or 'watermark'")
            inpainter = load_inpainter(f"{__package__}.mask_repair_fill:{CLASS_FOR_CATEGORY[category]}")
        stage = "inpainter" if inpainter is not None else fill
        if inpainter is not None:
            _, runs = inpaint_frames(out[sel], hole, inpainter, out=out[sel],
                                     cuts=[t - sel.start for t in cuts if sel.start <= t < sel.stop - 1])
            n = int(np.count_nonzero(hole.any(axis=(1, 2))))
            stats.notes.append(f"inpainter: {runs} model runs for {n} frames with pixels left to fill "
                               "(the others reuse a fill: same hole, same surroundings)")
            if callable(getattr(inpainter, "summary", None)):  # e.g. vclean/mask_repair_fill.py
                stats.notes.append(inpainter.summary())
        elif fill == "propainter":
            # neighbouring frames help ProPainter; their overlay stays marked, so it is not copied in
            lo, hi = max(sel.start - propainter.context, 0), min(sel.stop + propainter.context, len(frames))
            done = propainter_fill(out[lo:hi], remaining[lo:hi], propainter,
                                   cuts=[t - lo for t in cuts if lo <= t < hi - 1])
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
