"""Burned-in captions that change every moment: masks from temporal cues.

Video only, and ours: nothing here looks at a single image to decide "this is text"
(that is the images team's detector). Everything is a cue *in time*:

  switch   a caption appears, disappears or is replaced: in one frame (or over a fade of a
           few frames, every one of them changing it) a compact area changes a lot, while the
           frames just before and just after are steady. A moving person changes gradually,
           a camera pan moves edges (compensated here by the camera's shift between the
           frames), so neither looks like a switch.
  band     the rows where switches happen again and again over the video: where the
           captions are. It is learned from the video itself, and nothing outside it is a
           caption (scene text, a title card's logo).
  segment  the frames between two switches (or a shot cut, shots.py). Within one, the caption
           is fixed on the screen, so its mask is fixed too: one mask per segment.
  colour   the colours the captions are written in (a fill, an outline, a karaoke
           highlight), learned from the switches: the switched pixels show the caption on
           one side and all sorts of backgrounds on the other, so a colour that is common
           among them and much more common there than in the band at large is the
           caption's. No single frame says it.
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

During a fade both captions are half there, so its frames get the union of the two masks;
so does a frame next to a switch that still shows the other caption's letters (compression
smearing a switch: 8/12 there was none in the two real videos, and the dirtying team's
evaluator counts a mask on a frame with nothing to remove as a false alarm).

Two sources (clean.py --captions):
  temporal   the pixels come from the cues above (`temporal_caption_masks`): something to work
             with until the images team's detector is ready, not a text detector.
  detector   the pixels come from the images team's single-image detector (framedetect.py),
             and the cues above decide which of its findings are captions
             (`detector_caption_masks`): it says "there is text here", we say "it changes in
             time, so it is a caption and not text in the scene".

The thresholds are first guesses checked by eye on two real videos (8/12). The colours,
fades, the gaps after a caption and `union` were then fixed (8/12) on the dirtying team's six
subtitle videos (dirty-images/videos_subtitles, a true mask per frame), with the two real
videos checked against the masks first checked by eye.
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
    max_fade: int = 5         # a caption may also fade in or out over up to this many steps, each changing it
                              # by at least `steady` (a 3-frame fade in: 4 steps from nothing to all of it)
    work_scale: float = 0.5   # switches and the band are found at this scale (noise averages out)
    band_level: float = 0.3   # band = rows around the busiest one with >= this share of its switches
    band_margin: float = 0.6  # ... grown by this share of its height on each side (shadows, ascenders)
    min_band_switches: int = 3   # fewer full switches than this in the band: no captions found
    event_px: float = 0.01    # a switch moves at least this share of the band's area (work scale) ...
    event_noise: float = 4.0  # ... and this many times the band's usual flicker (75th percentile)
    still: float = 25.0       # caption pixels stay within this of the segment's median ...
    still_frac: float = 0.8   # ... in this share of its frames
    colour_tol: float = 40.0  # caption pixels are within this of a colour the captions switch on with
    colour_share: float = 0.1  # a caption colour: at least this share of the switched values ...
    colour_lift: float = 1.5   # ... this many times its share of the band's pixels overall ...
    colour_lift_out: float = 4.0  # ... and this many times its share of the picture outside the band
    max_colours: int = 3
    max_cover: float = 0.25   # more of the band than this in one caption colour, in a segment: that colour is
                              # the background there (an end card, a white wipe, a dark scene behind a black
                              # outline), not letters over a picture (8/12: letters 5-14%, outro 33-100%)
    side_margin: float = 20.0  # ... and closer to it, by this much, than on the other side of the switch
    side_share: float = 0.25   # a switch is evidence for the side with at least this share of the other's caption pixels
    shadow_level: float = 2.0  # the caption's shadow reaches as far as it changes the picture by this much ...
    max_shadow_px: int = 8     # ... at most (learned from the switches; the mask covers it: it is dirt too)
    evidence: int = 2         # switches on each side of a segment whose changes count as its evidence
    min_evidence: float = 0.2    # a piece is a caption if this share of it switched ...
    reach_px: int = 6         # ... and only its pixels within this distance of a switched pixel
    letter_gap: float = 0.35  # a letter next to the caption found: at most this share of the line height away ...
    letter_height: float = 1.2  # ... no taller than this share of it, on the same line ...
    neighbour_change: float = 0.6  # ... and the segment's picture differs from a neighbouring one in this share of it
    neighbour_rounds: int = 3  # (letter by letter)
    carry_share: float = 0.5  # a segment with no switch of its own goes on with its neighbour's caption if this
                              # share of it is still there
    union: int = 1            # frames on each side of a switch that may get both captions' masks ...
    residue: float = 0.2      # ... where this share of the other caption's letters shows in its colours
                              # (a switch smeared by compression; 8/12: none in the two real videos)
    dilate_px: int = 1        # final growth (the images team's fixer wants at most 1 px)


def _frame_shift(a: np.ndarray, b: np.ndarray, window: np.ndarray) -> np.ndarray:
    """2x3 matrix moving frame a onto frame b (camera shift, phase correlation)."""
    (dx, dy), _ = cv2.phaseCorrelate(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                     cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32), window)
    return np.float32([[1, 0, dx], [0, 1, dy]])


def switch_maps(frames: np.ndarray, options: CaptionOptions, shots: np.ndarray) -> np.ndarray:
    """(T-1,h,w) uint8 at work scale: L > 0 where a pixel switches from frame t to frame t+L.

    The pixel is steady for `hold` steps before frame t and after frame t+L, and changes by
    more than `jump` between the two. L = 1 is a switch in one step; L up to `max_fade` is a
    fade (or a pop-in), every step in between changing it by at least `steady`, also after the
    camera's shift in that step is compensated. The jump must
    show both on the screen and after compensating the camera's shift between the two frames
    (a pan moves edges, it does not switch them); steadiness is tested on the screen, where a
    caption is fixed.
    """
    s = options.work_scale
    small = np.stack([cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else f
                      for f in frames])
    n = len(frames) - 1
    h, w = small.shape[1:3]
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    calm = np.empty((n, h, w), bool)
    still = np.empty((n, h, w), bool)  # ... and steady in the world, after the camera's shift
    for t in range(n):
        calm[t] = cv2.absdiff(small[t + 1], small[t]).max(-1) < options.steady
        moved = cv2.warpAffine(small[t], _frame_shift(small[t], small[t + 1], window), (w, h),
                               borderMode=cv2.BORDER_REPLICATE)
        still[t] = cv2.absdiff(small[t + 1], moved).max(-1) < options.steady
    length = np.zeros((n, h, w), np.uint8)
    hold = options.hold
    for t in range(hold, n):
        moving = calm[t - hold:t].all(0)  # steady before frame t
        for fade in range(1, options.max_fade + 1):
            end = t + fade  # the frame the switch ends on
            if end + hold > n or shots[t - hold] != shots[end + hold]:
                break  # no steady frames after it, or the test would look across a shot cut
            if fade > 1:  # every step of a fade changes the pixel, on the screen and in the world (a pan
                # carries an edge across a pixel step by step too, but the camera's shift undoes that)
                moving &= ~(calm[end - 1] | still[end - 1])
                if fade == 2:
                    moving &= ~(calm[t] | still[t])
            if not moving.any():
                break
            found = moving & calm[end:end + hold].all(0) & (cv2.absdiff(small[end], small[t]).max(-1) > options.jump)
            if not found.any():
                continue
            moved = cv2.warpAffine(small[t], _frame_shift(small[t], small[end], window), (w, h),
                                   borderMode=cv2.BORDER_REPLICATE)
            found &= cv2.absdiff(small[end], moved).max(-1) > options.jump
            length[t][found] = fade
    return length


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


def find_switches(switches: np.ndarray, band: tuple[int, int], options: CaptionOptions
                  ) -> tuple[dict[int, int], np.ndarray]:
    """Switches of the captions, {step t: length L} (from frame t to frame t+L), and the per-step counts.

    switches: switch_maps' lengths. Where two found switches overlap (a fade seen from two
    starts), the one more pixels show is kept.
    """
    s = options.work_scale
    lo, hi = int(band[0] * s), max(int(np.ceil(band[1] * s)), int(band[0] * s) + 1)
    sub = switches[:, lo:hi]
    counts = np.count_nonzero(sub, axis=(1, 2))
    area = (hi - lo) * switches.shape[2]
    noise = float(np.percentile(counts, 75)) if len(counts) else 0.0  # most steps switch nothing
    level = max(options.event_px * area, options.event_noise * noise)
    events: dict[int, int] = {}
    last = None
    for t in (int(t) for t in np.flatnonzero(counts >= level)):
        fade = int(np.bincount(sub[t][sub[t] > 0]).argmax())
        if last is not None and t < last + events[last]:  # starts before the previous one has ended
            if counts[t] <= counts[last]:
                continue
            del events[last]
        events[t] = fade
        last = t
    return events, counts


def _segments(t_count: int, events: dict[int, int], cuts: list[int]) -> tuple[list[tuple[int, int]], list]:
    """(first, last) frames of the pieces between switches and cuts, and what lies between piece k and
    k+1: the step t of a switch (the frames t+1 .. t+L-1 of a fade belong to neither), or None (a cut)."""
    bounds = sorted([(t, t + fade, t) for t, fade in events.items()] + [(c, c + 1, None) for c in cuts],
                    key=lambda b: b[0])
    segments, links, start = [], [], 0
    for end, after, link in bounds:
        if end < start or after >= t_count:
            continue
        segments.append((start, end))
        links.append(link)
        start = after
    segments.append((start, t_count - 1))
    return segments, links


def _full_switch(frames: np.ndarray, t: int, fade: int, options: CaptionOptions, shots: np.ndarray) -> np.ndarray:
    """Pixels that switch from frame t to frame t+fade, at full resolution (frames: the band crop)."""
    end = t + fade
    lo, hi = t - options.hold, end + options.hold
    if lo < 0 or hi >= len(frames) or shots[lo] != shots[hi]:
        lo, hi = t, end  # too close to an end or a cut: the jump only
    jump = cv2.absdiff(frames[end], frames[t]).max(-1) > options.jump
    for k in range(lo, hi):
        step = cv2.absdiff(frames[k + 1], frames[k]).max(-1)
        if t <= k < end:
            if fade > 1:
                jump &= step >= options.steady  # every step of a fade changes it
        else:
            jump &= step < options.steady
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


def colour_distance(image: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """(...) float32: distance (max over B, G, R) from each pixel to the nearest colour of the palette."""
    img = image.astype(np.float32)
    return np.min([np.abs(img - c).max(-1) for c in palette], axis=0)


def caption_colours(crop: np.ndarray, events: dict[int, int], full_switch, options: CaptionOptions,
                    outside: np.ndarray | None = None) -> np.ndarray | None:
    """The colours the captions are written in, learned from their switches: (N,3) BGR, most common first.

    At every switch the switched pixels show the caption on one side and whatever was there
    on the other. Over many switches the background side is all sorts of colours, while the
    caption side is the same few (a fill, an outline, a highlight). A colour is the captions'
    if it is common among the switched values and much more common there than in the band at
    large and in the picture outside the band (`outside`: (N,3) pixels): the black outline of
    white letters over a dark scene is common among the switched values but just as common in
    the band, and a dark coat that keeps passing behind the captions is found above them too,
    so neither is learned; the shadow width covers an outline. If no colour stands out, the
    most common one is taken. Several switches of one video are needed; a single image cannot
    tell it.
    """
    values = []
    for t, fade in events.items():
        m = full_switch(t)
        values += [crop[t][m], crop[t + fade][m]]
    if not values:
        return None
    v = np.concatenate(values).astype(np.int32)
    if not len(v):
        return None

    def codes(a: np.ndarray) -> np.ndarray:
        q = a // 32  # 8 levels per channel
        return (q[..., 0] * 8 + q[..., 1]) * 8 + q[..., 2]

    c = codes(v)
    switched = np.bincount(c, minlength=512) / len(v)
    sample = crop[np.linspace(0, len(crop) - 1, min(len(crop), 200)).astype(int)].reshape(-1, 3).astype(np.int32)
    band = np.bincount(codes(sample), minlength=512) / len(sample)
    out = (np.bincount(codes(outside.astype(np.int32)), minlength=512) / len(outside)
           if outside is not None and len(outside) else np.zeros(512))
    palette: list[np.ndarray] = []
    for b in np.argsort(switched)[::-1]:
        if switched[b] < options.colour_share or len(palette) >= options.max_colours:
            break
        if switched[b] < options.colour_lift * band[b] or switched[b] < options.colour_lift_out * out[b]:
            continue  # as common in the band at large or elsewhere: the scene, or an outline over a dark scene
        colour = np.median(v[c == b], axis=0).astype(np.float32)
        if all(np.abs(colour - p).max() > options.colour_tol for p in palette):
            palette.append(colour)
    if not palette:  # nothing stands out: the most common colour, as before
        b = int(switched.argmax())
        palette.append(np.median(v[c == b], axis=0).astype(np.float32))
    return np.stack(palette)


def _segment_candidates(k: int, medians: np.ndarray, still: np.ndarray, palette: np.ndarray,
                        options: CaptionOptions) -> tuple[np.ndarray, bool]:
    """Pixels of the band that stay put during segment k in one of the captions' colours, and
    whether a colour was left out: one that covers more than `max_cover` of the band there is
    the background in that segment (a white end card, a dark scene behind a black outline)."""
    out = np.zeros(still[k].shape, bool)
    img = medians[k].astype(np.float32)
    dropped = False
    for c in palette:
        near = np.abs(img - c).max(-1) <= options.colour_tol
        if near.mean() > options.max_cover:
            dropped = True
        else:
            out |= near
    return still[k] & out, dropped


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


def shadow_width(crop: np.ndarray, events: dict[int, int], full_switch, palette: np.ndarray,
                 options: CaptionOptions) -> tuple[int, list[float]]:
    """How far around its letters a caption changes the picture (drop shadow, glow, soft edge), in px.

    At each switch, the pixels around the letters that appear or disappear (and are letters on
    neither side) are compared with and without the caption. The mean change by distance from
    the letters (signed: things moving behind average out) falls to that of pixels far away
    where the shadow ends. Returns (width, mean change per distance 1, 2, ...).
    """
    far = options.max_shadow_px + 8
    total, count = np.zeros(far + 1), np.zeros(far + 1)
    for t, fade in events.items():
        a, b = crop[t].astype(np.float32), crop[t + fade].astype(np.float32)
        on_a = colour_distance(a, palette) <= options.colour_tol
        on_b = colour_distance(b, palette) <= options.colour_tol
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
              seg_masks: list[np.ndarray], links: list, events: dict[int, int], union: int,
              shows=None) -> np.ndarray:
    """(T,H,W) masks: each segment's mask on its frames; the frames of a fade get both captions' masks,
    and up to `union` frames on each side of a switch get the other caption's mask too, where
    shows(k, f) says frame f still (already) shows segment k's caption (all of them if not given)."""
    masks = np.zeros((t_count, *shape), bool)
    y0, y1 = band
    for (a, b), m in zip(segments, seg_masks):
        masks[a:b + 1, y0:y1] = m
    for k in range(1, len(segments)):
        t = links[k - 1]  # the switch between segment k-1 and k
        if t is None:
            continue  # a shot cut: nothing is carried across
        end = t + events[t]
        masks[t + 1:end, y0:y1] |= seg_masks[k - 1] | seg_masks[k]  # a fade: both are half there
        for f in range(max(segments[k - 1][0], t + 1 - union), t + 1):
            if shows is None or shows(k, f):
                masks[f, y0:y1] |= seg_masks[k]
        for f in range(end, min(segments[k][1], end - 1 + union) + 1):
            if shows is None or shows(k - 1, f):
                masks[f, y0:y1] |= seg_masks[k - 1]
    return masks


def _evidence(k: int, segments, links, full_switch, n_side: int,
              closer=None, side_share: float = 0.0) -> np.ndarray | None:
    """Union of the switched pixels at up to `n_side` switches before and after segment k.

    closer(k, j): pixels in which segment k shows a caption colour and segment j does not; if
    given, a switch counts only where segment k is on the caption's side of it (it appeared
    before k or disappears after it), not where the neighbour's caption came or went; and only
    if that side holds at least `side_share` of what the other side holds there: when a caption
    goes, the few pixels where the picture left behind happens to be in a caption colour (a
    dark scene behind the black outline of white letters) are not a caption.
    """
    out = None
    for direction in (-1, 1):
        j, used = k, 0
        while used < n_side and 0 <= j < len(segments):
            link = j - 1 if direction < 0 else j  # links[i]: between segment i and i+1
            if not 0 <= link < len(links) or links[link] is None:
                break  # an end, or a shot cut
            t = links[link]
            m = full_switch(t)
            if closer is not None:
                mine = m & closer(k, j + direction)
                theirs = np.count_nonzero(m & closer(j + direction, k))
                m = mine if np.count_nonzero(mine) >= side_share * theirs else np.zeros_like(m)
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
    band = find_band(switches > 0, options, height)
    learned_here = band is not None
    if band is None and known and known.get("band"):
        band = tuple(known["band"])  # too few switches here to learn it: the band of the earlier piece
    if band is None:
        return np.zeros((t_count, height, width), bool), info
    info["learned_here"] = learned_here
    events, counts = find_switches(switches, band, options)
    del switches
    info["band"], info["switches"] = band, sorted(events)
    info["fades"] = {t: fade for t, fade in events.items() if fade > 1}
    y0, y1 = band
    crop = np.ascontiguousarray(frames[:, y0:y1])
    segments, links = _segments(t_count, events, cuts)
    info["segments"] = len(segments)
    cache: dict[int, np.ndarray] = {}

    def full_switch(t: int) -> np.ndarray:
        if t not in cache:
            cache[t] = _full_switch(crop, t, events[t], options, shots)
        return cache[t]

    if detect is None:
        medians, still = _segment_stills(crop, segments, options)
        pick = np.linspace(0, t_count - 1, min(t_count, 200)).astype(int)
        outside = np.concatenate([frames[pick, :y0].reshape(-1, 3), frames[pick, y1:].reshape(-1, 3)])
        colour = caption_colours(crop, events, full_switch, options, outside)
        if not learned_here and known.get("colour") is not None:
            colour = np.atleast_2d(np.asarray(known["colour"], np.float32))
        info["colour"] = None if colour is None else [[int(v) for v in c] for c in colour]
    closer = None
    if detect is None and colour is not None:
        off = np.stack([colour_distance(m, colour) for m in medians])  # (K,h,W): distance to the caption colours

        def closer(k: int, j: int) -> np.ndarray:
            return (off[k] <= options.colour_tol) & (off[k] + options.side_margin < off[j])

    blank = np.zeros((y1 - y0, width), bool)
    kept = [blank] * len(segments)
    if detect is None and colour is not None:
        shadow_px, info["shadow_profile"] = shadow_width(crop, events, full_switch, colour, options)
        if not learned_here and known.get("shadow_px") is not None:
            shadow_px = int(known["shadow_px"])
        info["shadow_px"] = shadow_px
        evidence = [_evidence(k, segments, links, full_switch, options.evidence, closer, options.side_share)
                    for k in range(len(segments))]
        found = [_segment_candidates(k, medians, still, colour, options) for k in range(len(segments))]
        candidates = [c for c, _ in found]
        info["bright_segments"] = sum(d for _, d in found)  # segments where a caption colour is the background

        def carried(k: int, j: int) -> np.ndarray:
            """Letters of segment j that stay as they are into segment k (no switch between them):
            two captions with a letter at the same place, so it never switched."""
            if links[min(k, j)] is None:
                return blank  # a shot cut
            same = np.abs(medians[k].astype(np.int16) - medians[j].astype(np.int16)).max(-1) < options.jump
            return kept[j] & same & candidates[k]

        for order in (range(len(segments)), range(len(segments) - 1, -1, -1)):  # forward, then backward
            for k in order:
                ev = blank if evidence[k] is None else evidence[k]
                j = k - 1 if order.step == 1 else k + 1
                if 0 <= j < len(segments):
                    c = carried(k, j)
                    # a caption of its own switched here and shares letters with j's, or j's caption goes on
                    # (most of it is still there): not a few outline pixels over a dark scene after it went
                    if ev.any() or np.count_nonzero(c) >= options.carry_share * np.count_nonzero(kept[j]):
                        ev = ev | c
                if ev.any():
                    kept[k] = kept[k] | _gate(candidates[k], ev, options)
        for k in range(len(segments)):
            if not kept[k].any():
                continue
            changed = blank.copy()  # the segment's picture is a caption's, its neighbour's is not
            for j in (k - 1, k + 1):
                if 0 <= j < len(segments) and links[min(k, j)] is not None:
                    differ = np.abs(medians[k].astype(np.int16) - medians[j].astype(np.int16)).max(-1) >= options.jump
                    changed |= closer(k, j) & differ
            kept[k] = _neighbour_letters(kept[k], candidates[k], changed, options)
        seg_masks = [_finish(m, options, shadow_px) for m in kept]

        def shows(k: int, f: int) -> bool:
            """Does frame f (next to a switch, in segment k-1 or k+1) still show segment k's letters?"""
            j = next(i for i, (a, b) in enumerate(segments) if a <= f <= b)
            letters = kept[k] & ~kept[j]
            if np.count_nonzero(letters) < 20:
                return False
            near = colour_distance(crop[f][letters], colour) <= options.colour_tol
            return near.mean() >= options.residue
    elif detect is not None:
        seg_masks = []
        for k, (a, b) in enumerate(segments):
            ev = _evidence(k, segments, links, full_switch, options.evidence)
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
    masks = _assemble(t_count, (height, width), band, segments, seg_masks, links, events, options.union,
                      shows if detect is None and colour is not None else None)
    info["frames_with_captions"] = int(masks.any(axis=(1, 2)).sum())
    return masks, info
