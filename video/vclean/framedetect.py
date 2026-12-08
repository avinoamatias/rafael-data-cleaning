"""Turning a single-image overlay detector into video masks.

The detector itself (text / logo / box finder on one image) belongs to the images
team; this module only makes its answers fit for video:

  1. it runs the detector on every `every`-th frame (detectors are slow) and gives
     each frame the union of the detections just before and after it - a mask a bit
     too big costs a few re-filled pixels, a mask too small leaves dirt behind;
  2. what is detected in most sampled frames (a logo) is added to every frame, so a
     frame where the detector missed it is still covered;
  3. it drops detections that move with the scene. One image cannot tell a caption
     burned into the video from a road sign that belongs to the scene - and the
     sign must be kept. With camera motion the video can: overlays stay put on the
     screen, scene content moves with the world (detect.motion_overlay_score).

Interface expected from the detector: a callable taking one frame (H,W,3 uint8,
BGR) and returning an (H,W) mask: bool, uint8 0/255, or float scores in [0,1].
Scores are cut at the detector's own threshold, so it gives the same mask here as on
images: a `threshold` attribute of the callable (the images team's predict.py uses the
one tuned on validation and saved in the checkpoint), or --detector-threshold; else 0.5.
The CLI loads it by name: --detector package.module:function.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .align import Aligner
from .detect import motion_overlay_score
from .mask import clean_mask

FrameDetector = Callable[[np.ndarray], np.ndarray]


def load_detector(spec: str) -> FrameDetector:
    """'package.module:function' (or 'path/to/file.py:function') -> the callable."""
    return load_attribute(spec, "--detector")


def load_attribute(spec: str, option: str):
    """'package.module:name' or 'path/to/file.py:name' -> that attribute of the module."""
    module_name, sep, func_name = spec.rpartition(":")
    if not sep or not module_name or not func_name:
        raise ValueError(f"{option} needs module:function, got {spec!r}")
    if module_name.endswith(".py"):
        path = Path(module_name).resolve()
        sys.path.insert(0, str(path.parent))
        module_name = path.stem
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def detect_with_frame_detector(frames: np.ndarray, detector: FrameDetector, every: int = 5,
                               persist_frac: float = 0.6, scene_veto: float = -0.2,
                               aligner: Aligner | None = None, dilate_px: int = 4,
                               threshold: float | None = None) -> tuple[np.ndarray, dict]:
    """Masks (T,H,W) for every frame from a per-image detector, plus an info dict.

    persist_frac  pixels detected in at least this fraction of sampled frames are
                  marked in all frames (static overlays the detector sometimes misses)
    scene_veto    a detected region whose motion score is below this moves with the
                  scene (scene text, a real sign): dropped. Only used when the camera moves.
    threshold     where float scores become overlay; None: the detector's `threshold`
                  attribute if it has one, else 0.5
    """
    t_count = len(frames)
    sampled = list(range(0, t_count, max(every, 1)))
    if sampled[-1] != t_count - 1:
        sampled.append(t_count - 1)
    threshold = detector_threshold(detector) if threshold is None else float(threshold)
    raw = np.stack([_as_mask(detector(frames[t]), frames.shape[1:3], threshold) for t in sampled])
    info: dict = {"sampled_frames": sampled, "threshold": threshold}

    # 3. scene veto, per region of each sampled detection
    score, pairs = motion_overlay_score(frames, aligner=aligner)
    info["camera_moves"] = pairs > 0
    info["motion_score"] = score
    rejected = 0
    if pairs:
        for k in range(len(sampled)):
            n, labels = cv2.connectedComponents(raw[k].astype(np.uint8))
            for lab in range(1, n):
                region = labels == lab
                if float(score[region].mean()) < scene_veto:
                    raw[k][region] = False
                    rejected += 1
    info["rejected_scene_regions"] = rejected

    # 2. persistent overlays go into every frame
    persistent = raw.mean(0) >= persist_frac
    # 1. every frame: union of the sampled detections around it (a sampled frame also takes
    #    its neighbours', so one missed detection does not leave a frame uncovered)
    masks = np.zeros(frames.shape[:3], bool)
    last = len(sampled) - 1
    for k, t in enumerate(sampled):
        prev_, next_ = raw[max(k - 1, 0)], raw[min(k + 1, last)]
        masks[t] = raw[k] | prev_ | next_
        if k < last:
            masks[t + 1:sampled[k + 1]] = raw[k] | next_
    masks |= persistent
    masks = np.stack([clean_mask(m, dilate_px=dilate_px) for m in masks])
    info["persistent_px"] = int(persistent.sum())
    return masks, info


def detect_captions_with_frame_detector(frames: np.ndarray, detector: FrameDetector, cuts: list[int] | None = None,
                                        threshold: float | None = None, options=None, known: dict | None = None
                                        ) -> tuple[np.ndarray, dict]:
    """Captions mode: masks (T,H,W) of the detector's findings that change in time, plus an info dict.

    Rules 2 and 3 above do not fit captions that change every moment: what is found in most
    frames would cover the whole caption strip in every frame, and the scene veto needs camera
    motion. Here instead (captions.py) the video is cut into segments at the caption switches and
    shot cuts, the detector's findings are joined within each segment, and only those in the
    caption band that switch are kept: text that stays the same all along a shot (printed on a
    wall) is not a caption and stays.
    """
    from .captions import detector_caption_masks
    threshold = detector_threshold(detector) if threshold is None else float(threshold)
    masks, info = detector_caption_masks(
        frames, lambda t: _as_mask(detector(frames[t]), frames.shape[1:3], threshold), cuts, options, known)
    info["threshold"] = threshold
    return masks, info


def detector_threshold(detector: FrameDetector) -> float:
    """The detector's own score threshold (its `threshold` attribute), else 0.5."""
    value = getattr(detector, "threshold", None)
    return 0.5 if value is None else float(value)


def _as_mask(result: np.ndarray, shape: tuple[int, int], threshold: float = 0.5) -> np.ndarray:
    result = np.asarray(result)
    if result.ndim == 3:
        result = result.max(-1)
    if result.dtype == bool:
        mask = result
    elif result.dtype == np.uint8:
        mask = result > 127  # 0/255 mask image
    else:
        mask = result >= threshold  # scores in [0, 1]
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return mask
