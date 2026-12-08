"""Finding screen-fixed overlays (watermarks, logos, captions, blocks) without training.

Core idea: an overlay is glued to the screen, the scene is glued to the world.
Take two frames t and s with camera motion between them and compare frame s with
  - frame t as is              ("screen" difference), and
  - frame t warped onto s      ("world" difference, camera motion removed).
Background pixels match after warping (world diff small, screen diff large);
overlay pixels match without warping (screen diff small, world diff large).
Accumulated over many pairs this gives a score in [-1, 1]; overlays -> +1.

It needs camera motion. With a static camera every pixel is screen-fixed and the
score has no evidence; appearance cues (text detector, colour, templates) cover
that case and are added separately.

Thresholds here are first guesses, to be tuned on the team's dirty videos.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from .align import Aligner, motion_magnitude
from .mask import clean_mask, score_to_mask


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)


def motion_overlay_score(frames: np.ndarray, aligner: Aligner | None = None, gap: int = 4,
                         stride: int = 2, min_motion_px: float = 2.0,
                         min_evidence: float = 4.0) -> tuple[np.ndarray, int]:
    """Per-pixel overlay score in [-1, 1] from motion consistency.

    Returns (score, number of frame pairs that had enough camera motion to count).
    Pixels without evidence (flat areas, no motion) score 0.
    """
    t_count, h, w = frames.shape[:3]
    aligner = aligner or Aligner(frames)
    ones = np.ones((h, w), np.uint8)
    # index 0: frame t warped onto s ("forward"), 1: s warped onto t ("backward")
    acc_screen = np.zeros((2, h, w), np.float32)
    acc_world = np.zeros((2, h, w), np.float32)
    n_valid = np.zeros((2, h, w), np.float32)
    used_pairs = 0

    for t in range(0, t_count - gap, stride):
        s = t + gap
        hom = aligner.homography(t, s)
        if hom is None or motion_magnitude(hom, (h, w)) < min_motion_px:
            continue
        g_t, g_s = _gray(frames[t]), _gray(frames[s])
        screen = np.abs(g_s - g_t)
        for k, (src, dst, hk) in enumerate(((g_t, g_s, hom), (g_s, g_t, np.linalg.inv(hom)))):
            warped = cv2.warpPerspective(src, hk, (w, h), flags=cv2.INTER_LINEAR)
            inside = cv2.warpPerspective(ones, hk, (w, h), flags=cv2.INTER_NEAREST) > 0
            acc_screen[k] += screen * inside
            acc_world[k] += np.abs(dst - warped) * inside
            n_valid[k] += inside
        used_pairs += 1

    if used_pairs == 0:
        return np.zeros((h, w), np.float32), 0
    total = acc_world + acc_screen
    per_direction = (acc_world - acc_screen) / np.maximum(total, 1e-6)
    # no evidence (flat area: both differences ~0) = unknown, not "background"
    per_direction[total / np.maximum(n_valid, 1) < min_evidence] = np.nan
    # Next to an overlay, a background pixel gets compared with the overlay itself in the
    # other frame and looks screen-fixed ("shadow"). The shadow falls on opposite sides in
    # the two directions, while a real overlay never scores negative in either: keep the
    # minimum over the directions that have evidence.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN = no evidence either way
        score = np.nanmin(per_direction, axis=0)
    return np.nan_to_num(score, nan=0.0), used_pairs


def edge_persistence(frames: np.ndarray, stride: int = 2, low: int = 50, high: int = 150) -> np.ndarray:
    """Fraction of frames in which each pixel is an edge. Overlay outlines stay near 1
    while the camera moves; scene edges move away. Also catches semi-transparent marks,
    whose outline is visible even though their body lets the background through."""
    sample = frames[::stride]
    acc = np.zeros(frames.shape[1:3], np.float32)
    for f in sample:
        acc += cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), low, high) > 0
    return acc / max(len(sample), 1)


def detect_static_overlay(frames: np.ndarray, score_threshold: float = 0.35,
                          edge_threshold: float = 0.9, dilate_px: int = 4,
                          aligner: Aligner | None = None) -> tuple[np.ndarray, dict]:
    """One mask for an overlay that stays put over `frames` (whole clip or a window).

    Returns (mask HxW bool, info dict with the score maps for debugging).
    """
    score, pairs = motion_overlay_score(frames, aligner=aligner)
    info = {"motion_score": score, "motion_pairs": pairs}
    raw = score_to_mask(score, score_threshold) if pairs else np.zeros(score.shape, bool)
    if pairs:
        # persistent edges are trusted only where the camera moved; otherwise every edge persists
        persist = edge_persistence(frames)
        info["edge_persistence"] = persist
        raw |= (persist > edge_threshold) & (score > 0)
    mask = clean_mask(raw, dilate_px=dilate_px)
    info["camera_moves"] = pairs > 0
    return mask, info


def detect_overlays(frames: np.ndarray, window: int | None = None, cuts: list[int] | None = None,
                    **kwargs) -> tuple[np.ndarray, list[dict]]:
    """Masks for every frame. window=None: one static mask for the whole clip.
    window=N: detect per block of N frames, for overlays that jump or change now and then.
    cuts: shot cuts (step t: between frames t and t+1); then every shot is detected on its own
    (with `window`, blocks within each shot), as an overlay may change at a cut."""
    if cuts:
        from .shots import shot_ranges
        masks = np.zeros(frames.shape[:3], bool)
        infos = []
        for shot in shot_ranges(len(frames), cuts):
            m, i = detect_overlays(frames[shot.start:shot.stop], window=window, **kwargs)
            masks[shot.start:shot.stop] = m
            infos += i
        return masks, infos
    t_count = len(frames)
    aligner = Aligner(frames)
    if window is None or window >= t_count:
        mask, info = detect_static_overlay(frames, aligner=aligner, **kwargs)
        return np.repeat(mask[None], t_count, axis=0), [info]
    masks = np.zeros(frames.shape[:3], bool)
    infos = []
    for start in range(0, t_count, window):
        stop = min(start + window, t_count)
        sub = frames[start:stop]
        mask, info = detect_static_overlay(sub, **kwargs)
        masks[start:stop] = mask
        infos.append(info)
    return masks, infos
