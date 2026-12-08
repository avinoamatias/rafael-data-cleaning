"""Shot cuts: where the video jumps to another shot, so that no stage works across it.

A cut is a temporal cue (ours): the whole picture changes from one frame to the next,
while the frames around it change little. Edited videos (interviews, talks) cut between
speakers and to title cards; copying a pixel, reusing a fill or estimating motion across
such a cut mixes two scenes.

The measure is cheap and robust to camera motion: both frames are shrunk to `side` px,
and for each block of a grid x grid layout the best match of the next frame within
+-`search` px of the previous one is found (local motion compensation). The score of a
step t -> t+1 is the fraction of blocks that still differ by more than `level` grey levels.
A camera pan or zoom keeps the score low (the blocks are found shifted); a cut does not.

A cut is a *spike*: score >= `min_score`, and higher than every score within `radius`
steps on both sides by at least `min_spike`. Fast motion raises the score for several
steps in a row (no spike); a dissolve to a title card also spreads over several steps, so
it is not a cut, but restore's aligner already refuses to align frames that differ that much.

Measured on the eight videos at hand (8/12): the 8 cuts of the interview video have
score 0.17-0.33 and spike 0.17-0.31; everything else, including the camera pans of the
dirtying team's moving-camera videos (score up to 0.27, not a spike), has spike <= 0.09.
"""
from __future__ import annotations

import cv2
import numpy as np


def cut_scores(frames: np.ndarray, side: int = 160, search: int = 4, grid: int = 10,
               level: float = 12.0) -> np.ndarray:
    """(T-1,) float: for each step t -> t+1, the fraction of blocks that changed after
    local motion compensation (0 = same picture, 1 = everything changed)."""
    t_count = len(frames)
    if t_count < 2:
        return np.zeros(0, np.float32)
    h, w = frames.shape[1:3]
    scale = min(1.0, side / max(h, w))
    size = (max(round(w * scale), grid), max(round(h * scale), grid))
    small = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
                      for f in frames]).astype(np.float32)
    sh, sw = small.shape[1:]
    ys = np.linspace(0, sh, grid + 1).astype(int)
    xs = np.linspace(0, sw, grid + 1).astype(int)
    area = np.outer(np.diff(ys), np.diff(xs)).astype(np.float32)
    scores = np.zeros(t_count - 1, np.float32)
    r = search
    for start in range(0, t_count - 1, 256):  # bounded memory
        stop = min(start + 256, t_count - 1)
        prev, nxt = small[start:stop], small[start + 1:stop + 1]
        pad = np.pad(prev, ((0, 0), (r, r), (r, r)), mode="edge")
        best = None
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d = np.abs(pad[:, r + dy:r + dy + sh, r + dx:r + dx + sw] - nxt)
                blocks = np.add.reduceat(np.add.reduceat(d, ys[:-1], axis=1), xs[:-1], axis=2) / area
                best = blocks if best is None else np.minimum(best, blocks)
        scores[start:stop] = (best > level).mean((1, 2))
    return scores


def find_cuts(frames: np.ndarray, min_score: float = 0.15, min_spike: float = 0.12, radius: int = 3,
              scores: np.ndarray | None = None) -> list[int]:
    """Steps t (cut between frame t and t+1) where the video jumps to another shot."""
    s = cut_scores(frames) if scores is None else scores
    cuts = []
    for t in range(len(s)):
        around = np.concatenate([s[max(t - radius, 0):t], s[t + 1:t + 1 + radius]])
        if s[t] >= min_score and s[t] - (around.max() if len(around) else 0.0) >= min_spike:
            cuts.append(t)
    return cuts


def shot_ranges(t_count: int, cuts: list[int] | None) -> list[range]:
    """Frame ranges of the shots between `cuts` (cut t: between frame t and t+1)."""
    bounds = [0] + sorted(c + 1 for c in (cuts or []) if 0 <= c < t_count - 1) + [t_count]
    return [range(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def shot_ids(t_count: int, cuts: list[int] | None) -> np.ndarray:
    """(T,) int: the shot number of every frame."""
    ids = np.zeros(t_count, np.int32)
    for k, r in enumerate(shot_ranges(t_count, cuts)):
        ids[r.start:r.stop] = k
    return ids
