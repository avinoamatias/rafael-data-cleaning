"""Burned-in captions that change every moment: masks from temporal cues.

Video only, and ours: nothing here looks at a single image to decide "this is text"
(that is the images team's detector). Everything is a cue *in time*:

  switch   a caption appears, disappears or is replaced in one step: in one frame a compact
           area changes a lot, while the frames just before and just after it are steady.
           A moving person changes gradually, a camera pan moves edges (compensated here by
           the camera's shift between the two frames), so neither looks like a switch.
  band     the rows where switches happen again and again over the video: where the
           captions are. It is learned from the video itself, and nothing outside it is a
           caption (scene text, a title card's logo).
  segment  the frames between two switches (or a shot cut, shots.py). Within one, the caption
           is fixed on the screen, so its mask is fixed too: one mask per segment.
  colour   the colour the captions are written in, learned from the switches: the switched
           pixels show the caption on one side and all sorts of backgrounds on the other,
           so the most common colour among them is the caption's. No single frame says it.
  caption  in a segment, the pixels that stay put on the screen, are in the captions'
           colour (and closer to it than on the other side of the switch), and belong to a
           piece that switched at one of the switches next to the segment. Text that is
           there all along (printed on a wall) never switches, so it stays. A letter that
           two captions in a row share never switches either: it is carried over from the
           neighbouring segment when the picture there is the same. A thin letter over a
           moving background (a skirt, a hand) fails the frame-by-frame switch test; it is
           taken when it stands on the text line right next to letters already found and
           the segment's median picture there differs from the neighbouring segment's.
  shadow   how far around its letters a caption changes the picture (drop shadow, glow),
           learned from the switches too; the mask is grown by it.

At a switch both captions may be half there (fade, compression), so the frames on both
sides of it get the union of the two masks.

Two sources (clean.py --captions):
  temporal   the pixels come from the cues above (`temporal_caption_masks`): something to work
             with until the images team's detector is ready, not a text detector.
  detector   the pixels come from the images team's single-image detector (framedetect.py),
             and the cues above decide which of its findings are captions
             (`detector_caption_masks`): it says "there is text here", we say "it changes in
             time, so it is a caption and not text in the scene".

The thresholds are first guesses checked by eye on two real videos (8/12), not tuned on
any score.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .shots import shot_ids


@dataclass
class CaptionOptions:
    jump: float = 40.0        # a switching pixel changes by more than this (max over B, G, R) in one frame
    steady: float = 15.0      # ... and by less than this in each of the `hold` frames before and after it
    hold: int = 3             # (3: some videos repeat each frame 3 times, so 2 calm steps prove nothing)
    work_scale: float = 0.5   # switches and the band are found at this scale (noise averages out)
    band_level: float = 0.3   # band = rows around the busiest one with >= this share of its switches
    band_margin: float = 0.6  # ... grown by this share of its height on each side (shadows, ascenders)
    min_band_switches: int = 3   # fewer full switches than this in the band: no captions found
    event_px: float = 0.01    # a switch moves at least this share of the band's area (work scale) ...
    event_noise: float = 4.0  # ... and this many times the band's usual flicker (75th percentile)
    still: float = 25.0       # caption pixels stay within this of the segment's median ...
    still_frac: float = 0.8   # ... in this share of its frames
    colour_tol: float = 40.0  # caption pixels are within this of the colour the captions switch on with
    max_cover: float = 0.25   # more of the band than this in the captions' colour: a bright background (an end
                              # card, a white wipe), not letters over a picture (8/12: letters 5-14%, outro 33-100%)
    side_margin: float = 20.0  # ... and closer to it, by this much, than on the other side of the switch
    shadow_level: float = 2.0  # the caption's shadow reaches as far as it changes the picture by this much ...
    max_shadow_px: int = 8     # ... at most (learned from the switches; the mask covers it: it is dirt too)
    evidence: int = 2         # switches on each side of a segment whose changes count as its evidence
    min_evidence: float = 0.2    # a piece is a caption if this share of it switched ...
    reach_px: int = 6         # ... and only its pixels within this distance of a switched pixel
    letter_gap: float = 0.35  # a letter next to the caption found: at most this share of the line height away ...
    letter_height: float = 1.2  # ... no taller than this share of it, on the same line ...
    neighbour_change: float = 0.6  # ... and the segment's picture differs from a neighbouring one in this share of it
    neighbour_rounds: int = 3  # (letter by letter)
    union: int = 1            # frames on each side of a switch that get both captions' masks
    dilate_px: int = 1        # final growth (the images team's fixer wants at most 1 px)


def _steady_steps(diff: np.ndarray, hold: int, steady: float, shots: np.ndarray) -> np.ndarray:
    """(T-1,H,W) bool: steps t whose pixels were steady for `hold` steps before and after."""
    n = len(diff)
    ok = np.zeros(diff.shape, bool)
    calm = diff < steady
    for t in range(hold, n - hold):
        if shots[t - hold] != shots[t + 1 + hold]:
            continue  # the steadiness test would look across a shot cut
        m = np.ones(diff.shape[1:], bool)
        for k in range(1, hold + 1):
            m &= calm[t - k] & calm[t + k]
        ok[t] = m
    return ok


def _frame_shift(a: np.ndarray, b: np.ndarray, window: np.ndarray) -> np.ndarray:
    """2x3 matrix moving frame a onto frame b (camera shift, phase correlation)."""
    (dx, dy), _ = cv2.phaseCorrelate(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                     cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32), window)
    return np.float32([[1, 0, dx], [0, 1, dy]])


def switch_maps(frames: np.ndarray, options: CaptionOptions, shots: np.ndarray) -> np.ndarray:
    """(T-1,h,w) bool at work scale: pixels that switched between frame t and t+1.

    The jump must show both on the screen and after compensating the camera's shift
    between the two frames (a pan moves edges, it does not switch them); steadiness is
    tested on the screen, where a caption is fixed.
    """
    s = options.work_scale
    small = np.stack([cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else f
                      for f in frames])
    h, w = small.shape[1:3]
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    screen = np.empty((len(frames) - 1, h, w), np.uint8)
    world = np.empty_like(screen)
    for t in range(len(frames) - 1):
        screen[t] = cv2.absdiff(small[t + 1], small[t]).max(-1)
        moved = cv2.warpAffine(small[t], _frame_shift(small[t], small[t + 1], window), (w, h),
                               borderMode=cv2.BORDER_REPLICATE)
        world[t] = cv2.absdiff(small[t + 1], moved).max(-1)
    jump = np.minimum(screen, world) > options.jump
    jump &= _steady_steps(screen, options.hold, options.steady, shots)
    cut = shots[:-1] != shots[1:]
    jump[cut] = False
    return jump


def find_band(switches: np.ndarray, options: CaptionOptions, height: int) -> tuple[int, int] | None:
    """Rows (y0, y1) at full resolution where captions switch, or None if there are none."""
    profile = switches.sum((0, 2)).astype(np.float64)
    if not profile.any():
        return None
    profile = np.convolve(profile, np.ones(3) / 3, "same")
    peak = int(np.argmax(profile))
    lo = hi = peak
    while lo > 0 and profile[lo - 1] >= options.band_level * profile[peak]:
        lo -= 1
    while hi < len(profile) - 1 and profile[hi + 1] >= options.band_level * profile[peak]:
        hi += 1
    # a caption switch moves at least event_px of the band: are there a few of them?
    area = (hi - lo + 1) * switches.shape[2]
    counts = switches[:, lo:hi + 1].sum((1, 2))
    if np.count_nonzero(counts >= options.event_px * area) < options.min_band_switches:
        return None
    s = options.work_scale
    margin = options.band_margin * (hi - lo + 1)
    y0 = max(int(np.floor((lo - margin) / s)), 0)
    y1 = min(int(np.ceil((hi + 1 + margin) / s)), height)
    return y0, y1


def find_switches(switches: np.ndarray, band: tuple[int, int], options: CaptionOptions) -> tuple[list[int], np.ndarray]:
    """Steps t (between frame t and t+1) where the caption switches, and the per-step counts."""
    s = options.work_scale
    lo, hi = int(band[0] * s), max(int(np.ceil(band[1] * s)), int(band[0] * s) + 1)
    counts = switches[:, lo:hi].sum((1, 2))
    area = (hi - lo) * switches.shape[2]
    noise = float(np.percentile(counts, 75)) if len(counts) else 0.0  # most steps switch nothing
    level = max(options.event_px * area, options.event_noise * noise)
    return [int(t) for t in np.flatnonzero(counts >= level)], counts


def _segments(t_count: int, switches: list[int], cuts: list[int]) -> list[tuple[int, int]]:
    """(first, last) frames of the pieces between switches and cuts."""
    bounds = sorted(set(switches) | set(cuts))
    starts = [0] + [b + 1 for b in bounds if b + 1 < t_count]
    ends = [b for b in bounds if b + 1 < t_count] + [t_count - 1]
    return [(a, b) for a, b in zip(starts, ends) if b >= a]


def _full_switch(frames: np.ndarray, t: int, options: CaptionOptions, shots: np.ndarray) -> np.ndarray:
    """Switched pixels of step t at full resolution (frames: the band crop)."""
    lo, hi = t - options.hold, t + 1 + options.hold
    if lo < 0 or hi >= len(frames) or shots[lo] != shots[hi]:
        lo, hi = max(t, 0), min(t + 1, len(frames) - 1)  # too close to an end or a cut: jump only
    jump = cv2.absdiff(frames[t + 1], frames[t]).max(-1) > options.jump
    for k in range(lo, t):
        jump &= cv2.absdiff(frames[k + 1], frames[k]).max(-1) < options.steady
    for k in range(t + 1, hi):
        jump &= cv2.absdiff(frames[k + 1], frames[k]).max(-1) < options.steady
    return jump


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _segment_stills(crop: np.ndarray, segments: list[tuple[int, int]], options: CaptionOptions
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Per segment: the median picture of the band (K,h,W,3) and where it stays put (K,h,W)."""
    medians = np.empty((len(segments), *crop.shape[1:]), np.uint8)
    still = np.empty((len(segments), *crop.shape[1:3]), bool)
    for k, (a, b) in enumerate(segments):
        seg = crop[a:b + 1]
        median = np.median(seg, axis=0)
        medians[k] = np.rint(median)
        close = np.abs(seg.astype(np.int16) - median.astype(np.int16)).max(-1) <= options.still
        still[k] = close.mean(0) >= options.still_frac
    return medians, still


def caption_colour(crop: np.ndarray, steps: list[int], full_switch) -> np.ndarray | None:
    """The colour the captions are written in, learned from their switches: (3,) BGR.

    At every switch the switched pixels show the caption on one side and whatever was there
    on the other. Over many switches the background side is all sorts of colours, while the
    caption side is the same few: the most common colour among the switched values. This
    takes many switches of one video; a single image cannot tell it.
    """
    values = []
    for t in steps:
        m = full_switch(t)
        values += [crop[t][m], crop[t + 1][m]]
    if not values:
        return None
    v = np.concatenate(values).astype(np.int32)
    q = v // 32  # 8 levels per channel
    codes = (q[:, 0] * 8 + q[:, 1]) * 8 + q[:, 2]
    mode = np.bincount(codes, minlength=512).argmax()
    return np.median(v[codes == mode], axis=0).astype(np.float32)


def _segment_candidates(k: int, medians: np.ndarray, still: np.ndarray, colour: np.ndarray,
                        options: CaptionOptions) -> np.ndarray:
    """Pixels of the band that stay put during segment k in the captions' colour."""
    near = np.abs(medians[k].astype(np.float32) - colour).max(-1) <= options.colour_tol
    return still[k] & near


def _gate(candidates: np.ndarray, evidence: np.ndarray, options: CaptionOptions) -> np.ndarray:
    """Keep the pieces of `candidates` that switched (enough of their pixels are in `evidence`),
    and in them only the pixels near a switched one."""
    if not evidence.any() or not candidates.any():
        return np.zeros_like(candidates)
    joined = cv2.dilate(candidates.astype(np.uint8), _disk(2))  # the letters of a word
    n, labels = cv2.connectedComponents(joined)
    area = np.bincount(labels[candidates], minlength=n)
    hits = np.bincount(labels[candidates & evidence], minlength=n)
    keep = (hits >= options.min_evidence * np.maximum(area, 1)) & (hits > 0)
    keep[0] = False
    near = cv2.dilate(evidence.astype(np.uint8), _disk(options.reach_px)) > 0
    return keep[labels] & candidates & near


def _neighbour_letters(kept: np.ndarray, candidates: np.ndarray, changed: np.ndarray,
                       options: CaptionOptions) -> np.ndarray:
    """Pieces of `candidates` next to the caption already found (`kept`) on its text line,
    that are not taller than its letters and whose picture differs from the neighbouring
    segments (`changed`): a thin letter over a moving background (a skirt, a hand) never
    passes the frame-by-frame switch test, but the segment medians show it came and went."""
    out = kept.copy()
    for _ in range(options.neighbour_rounds):
        n_k, lab_k, st_k, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
        if n_k <= 1:
            break
        tall = st_k[1:, cv2.CC_STAT_HEIGHT]
        line_h = int(np.percentile(tall, 90))
        rows = np.flatnonzero(out.any(1))
        top, bottom = rows.min(), rows.max()
        gap = max(3, int(round(options.letter_gap * line_h)))
        near = cv2.dilate(out.astype(np.uint8), np.ones((1, 2 * gap + 1), np.uint8)) > 0
        rest = candidates & ~out
        n, lab, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
        if n <= 1:
            break
        touch = np.bincount(lab[near & rest], minlength=n)
        area = np.bincount(lab[rest], minlength=n)
        hits = np.bincount(lab[rest & changed], minlength=n)
        y0, h = st[:, cv2.CC_STAT_TOP], st[:, cv2.CC_STAT_HEIGHT]
        ok = ((touch > 0) & (h <= options.letter_height * line_h) & (hits >= options.neighbour_change * np.maximum(area, 1))
              & (y0 >= top - line_h // 4) & (y0 + h - 1 <= bottom + line_h // 4))
        ok[0] = False
        if not ok.any():
            break
        out |= ok[lab]
    return out


def shadow_width(crop: np.ndarray, steps: list[int], full_switch, colour: np.ndarray,
                 options: CaptionOptions) -> tuple[int, list[float]]:
    """How far around its letters a caption changes the picture (drop shadow, glow, soft edge), in px.

    At each switch, the pixels around the letters that appear or disappear (and are letters on
    neither side) are compared with and without the caption. The mean change by distance from
    the letters (signed: things moving behind average out) falls to that of pixels far away
    where the shadow ends. Returns (width, mean change per distance 1, 2, ...).
    """
    far = options.max_shadow_px + 8
    total, count = np.zeros(far + 1), np.zeros(far + 1)
    for t in steps:
        a, b = crop[t].astype(np.float32), crop[t + 1].astype(np.float32)
        on_a = np.abs(a - colour).max(-1) <= options.colour_tol
        on_b = np.abs(b - colour).max(-1) <= options.colour_tol
        switched = full_switch(t)
        for letters, with_caption, without in ((on_b & ~on_a & switched, b, a), (on_a & ~on_b & switched, a, b)):
            if not letters.any():
                continue
            dist = cv2.distanceTransform((~letters).astype(np.uint8), cv2.DIST_L2, 3)
            change = (with_caption - without).mean(-1)
            ring = np.minimum(np.ceil(dist).astype(np.int32), far)
            sel = (ring >= 1) & ~(on_a | on_b)
            total += np.bincount(ring[sel], change[sel], far + 1)
            count += np.bincount(ring[sel], minlength=far + 1)
    mean = total / np.maximum(count, 1)
    floor = float(np.average(mean[options.max_shadow_px + 1:far], weights=count[options.max_shadow_px + 1:far] + 1e-9))
    width = 0
    for d in range(1, options.max_shadow_px + 1):
        if count[d] == 0 or abs(mean[d] - floor) < options.shadow_level:
            break
        width = d
    return width, [round(float(v - floor), 1) for v in mean[1:options.max_shadow_px + 1]]


def _finish(mask: np.ndarray, options: CaptionOptions, shadow_px: int = 0) -> np.ndarray:
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grow = shadow_px + options.dilate_px
    if grow:
        m = cv2.dilate(m, _disk(grow))
    return m > 0


def _assemble(t_count: int, shape: tuple[int, int], band: tuple[int, int], segments: list[tuple[int, int]],
              seg_masks: list[np.ndarray], switch_steps: set[int], union: int) -> np.ndarray:
    """(T,H,W) masks: each segment's mask on its frames, the union of both around a switch."""
    masks = np.zeros((t_count, *shape), bool)
    y0, y1 = band
    for (a, b), m in zip(segments, seg_masks):
        masks[a:b + 1, y0:y1] = m
    for k in range(1, len(segments)):
        t = segments[k][0] - 1  # the step between segment k-1 and k
        if t not in switch_steps:
            continue  # a shot cut: nothing is carried across
        prev_m, next_m = seg_masks[k - 1], seg_masks[k]
        both = prev_m | next_m
        first = max(segments[k - 1][0], t + 1 - union)
        last = min(segments[k][1], t + union)
        masks[first:last + 1, y0:y1] |= both
    return masks


def _evidence(k: int, segments, switch_steps, full_switch, n_side: int,
              closer=None) -> np.ndarray | None:
    """Union of the switched pixels at up to `n_side` switches before and after segment k.

    closer(k, j): pixels in which segment k is closer to the captions' colour than segment j;
    if given, a switch counts only where segment k is on the caption's side of it (it appeared
    before k or disappears after it), not where the neighbour's caption came or went.
    """
    out = None
    for direction in (-1, 1):
        j, used = k, 0
        while used < n_side and 0 <= j < len(segments):
            t = segments[j][0] - 1 if direction < 0 else segments[j][1]
            if t < 0 or t not in switch_steps:
                break
            m = full_switch(t)
            if closer is not None:
                m = m & closer(k, j + direction)
            out = m.copy() if out is None else out | m
            used += 1
            j += direction
    return out


def temporal_caption_masks(frames: np.ndarray, cuts: list[int] | None = None,
                           options: CaptionOptions | None = None, known: dict | None = None
                           ) -> tuple[np.ndarray, dict]:
    """Caption masks (T,H,W) for every frame from temporal cues alone, plus an info dict.

    known: what an earlier piece of the same video taught (its info: band, colour, shadow_px),
    used when this piece has too few switches to learn the band itself (a short chunk).
    """
    return _caption_masks(frames, cuts, options or CaptionOptions(), detect=None, known=known)


def detector_caption_masks(frames: np.ndarray, detect, cuts: list[int] | None = None,
                           options: CaptionOptions | None = None, known: dict | None = None
                           ) -> tuple[np.ndarray, dict]:
    """Caption masks from a single-image detector: the detections that change in time are captions.

    detect(t) -> (H,W) bool mask of frame t (framedetect.py wraps the images team's detector).
    Per segment (between switches) it runs on the middle frame, and on the second and the
    next-to-last frame of a longer one (not next to a switch, where two captions may blend),
    and the detections are joined. What lies outside the band, or never switches, is dropped:
    text detected all along a shot (printed on a wall) does not switch and stays.
    """
    return _caption_masks(frames, cuts, options or CaptionOptions(), detect=detect, known=known)


def _caption_masks(frames: np.ndarray, cuts: list[int] | None, options: CaptionOptions,
                   detect=None, known: dict | None = None) -> tuple[np.ndarray, dict]:
    t_count, height, width = frames.shape[:3]
    cuts = sorted(c for c in set(cuts or []) if 0 <= c < t_count - 1)
    shots = shot_ids(t_count, cuts)
    info: dict = {"band": None, "switches": [], "segments": 0, "frames_with_captions": 0}
    if t_count < 2:
        return np.zeros((t_count, height, width), bool), info
    switches = switch_maps(frames, options, shots)
    band = find_band(switches, options, height)
    learned_here = band is not None
    if band is None and known and known.get("band"):
        band = tuple(known["band"])  # too few switches here to learn it: the band of the earlier piece
    if band is None:
        return np.zeros((t_count, height, width), bool), info
    info["learned_here"] = learned_here
    steps, counts = find_switches(switches, band, options)
    del switches
    info["band"], info["switches"] = band, steps
    y0, y1 = band
    crop = np.ascontiguousarray(frames[:, y0:y1])
    segments = _segments(t_count, steps, cuts)
    info["segments"] = len(segments)
    switch_steps = set(steps)
    cache: dict[int, np.ndarray] = {}

    def full_switch(t: int) -> np.ndarray:
        if t not in cache:
            cache[t] = _full_switch(crop, t, options, shots)
        return cache[t]

    if detect is None:
        medians, still = _segment_stills(crop, segments, options)
        colour = caption_colour(crop, steps, full_switch)
        if not learned_here and known.get("colour") is not None:
            colour = np.asarray(known["colour"], np.float32)
        info["colour"] = None if colour is None else [int(c) for c in colour]
    closer = None
    if detect is None and colour is not None:
        off = np.abs(medians.astype(np.float32) - colour).max(-1)  # (K,h,W): distance to the caption colour

        def closer(k: int, j: int) -> np.ndarray:
            return off[k] + options.side_margin < off[j]

    blank = np.zeros((y1 - y0, width), bool)
    kept = [blank] * len(segments)
    if detect is None and colour is not None:
        shadow_px, info["shadow_profile"] = shadow_width(crop, steps, full_switch, colour, options)
        if not learned_here and known.get("shadow_px") is not None:
            shadow_px = int(known["shadow_px"])
        info["shadow_px"] = shadow_px
        evidence = [_evidence(k, segments, switch_steps, full_switch, options.evidence, closer)
                    for k in range(len(segments))]
        candidates = [_segment_candidates(k, medians, still, colour, options) for k in range(len(segments))]
        candidates = [blank if c.mean() > options.max_cover else c for c in candidates]
        info["bright_segments"] = sum(c is blank for c in candidates)

        def carried(k: int, j: int) -> np.ndarray:
            """Letters of segment j that stay as they are into segment k (no switch between them):
            two captions with a letter at the same place, so it never switched."""
            if segments[min(k, j)][1] not in switch_steps:
                return blank  # a shot cut
            same = np.abs(medians[k].astype(np.int16) - medians[j].astype(np.int16)).max(-1) < options.jump
            return kept[j] & same & candidates[k]

        for order in (range(len(segments)), range(len(segments) - 1, -1, -1)):  # forward, then backward
            for k in order:
                ev = blank if evidence[k] is None else evidence[k]
                j = k - 1 if order.step == 1 else k + 1
                if 0 <= j < len(segments):
                    ev = ev | carried(k, j)
                if ev.any():
                    kept[k] = kept[k] | _gate(candidates[k], ev, options)
        for k in range(len(segments)):
            if not kept[k].any():
                continue
            changed = blank.copy()  # the segment's picture is a caption's, its neighbour's is not
            for j in (k - 1, k + 1):
                if 0 <= j < len(segments) and segments[min(k, j)][1] in switch_steps:
                    differ = np.abs(medians[k].astype(np.int16) - medians[j].astype(np.int16)).max(-1) >= options.jump
                    changed |= closer(k, j) & differ
            kept[k] = _neighbour_letters(kept[k], candidates[k], changed, options)
        seg_masks = [_finish(m, options, shadow_px) for m in kept]
    elif detect is not None:
        seg_masks = []
        for k, (a, b) in enumerate(segments):
            ev = _evidence(k, segments, switch_steps, full_switch, options.evidence)
            if ev is None:
                seg_masks.append(blank)
                continue
            runs = sorted({(a + b) // 2} | ({a + 1, b - 1} if b - a >= 4 else set()))
            found = np.zeros((y1 - y0, width), bool)
            for t in runs:
                found |= np.asarray(detect(t), bool)[y0:y1]
            info["detector_runs"] = info.get("detector_runs", 0) + len(runs)
            seg_masks.append(_finish(_gate(found, ev, options), options))
    else:
        seg_masks = kept
    masks = _assemble(t_count, (height, width), band, segments, seg_masks, switch_steps, options.union)
    info["frames_with_captions"] = int(masks.any(axis=(1, 2)).sum())
    return masks, info
