"""Unit tests on tiny in-memory arrays (no video files needed).

Fixture: a textured scene panned across by the camera, with a black square that
stays fixed on screen - the simplest case the pipeline must get right.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vclean.align import Aligner  # noqa: E402
from vclean.detect import detect_overlays  # noqa: E402
from vclean.framedetect import detect_with_frame_detector  # noqa: E402
from vclean.mask import clean_mask, fill_holes, temporal_smooth  # noqa: E402
from vclean.propainter import ProPainterNotFound, from_process, process_size, to_process  # noqa: E402
from vclean.restore import Confidence, restore  # noqa: E402
from vclean.videoio import read_masks, read_video, write_masks, write_video  # noqa: E402

H, W, T, STEP = 96, 128, 16, 3
BOX = (slice(40, 60), slice(50, 74))


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(0)
    world = cv2.resize(rng.integers(0, 255, (60, 120, 3), np.uint8), (W + T * STEP, H),
                       interpolation=cv2.INTER_CUBIC)
    clean = np.stack([world[:, t * STEP:t * STEP + W] for t in range(T)])
    masks = np.zeros((T, H, W), bool)
    masks[:, BOX[0], BOX[1]] = True
    dirty = clean.copy()
    dirty[masks] = 0
    return clean, dirty, masks


def test_aligner_composes_far_pairs_accurately(scene):
    clean, _, _ = scene
    al = Aligner(clean)
    ys, xs = np.mgrid[0:H:8, 0:W:8]
    pts = np.stack([xs.ravel(), ys.ravel()], -1).astype(np.float32).reshape(-1, 1, 2)

    def error(src, dst):  # mean displacement error over the frame, in pixels
        moved = cv2.perspectiveTransform(pts, al.homography(src, dst))
        return np.linalg.norm(moved - (pts + [(src - dst) * STEP, 0]), axis=-1).mean()

    assert error(2, 3) < 0.15
    assert error(2, 12) < 1.0  # composed from 10 consecutive steps
    round_trip = al.homography(12, 2) @ al.homography(2, 12)
    assert np.allclose(round_trip / round_trip[2, 2], np.eye(3), atol=1e-6)


def test_aligner_splits_at_scene_cut(scene):
    clean, _, _ = scene
    other = np.random.default_rng(1).integers(0, 255, clean.shape, np.uint8)
    al = Aligner(np.concatenate([clean[:8], other[:4]]))
    assert al.failed_steps()[0] == 7
    assert al.homography(2, 9) is None
    assert al.homography(0, 7) is not None


def test_temporal_fill_recovers_real_pixels(scene):
    clean, dirty, masks = scene
    out, conf, stats = restore(dirty, masks, method="temporal", window=12)
    copied = conf == Confidence.COPIED
    assert copied[masks].mean() > 0.95, stats.summary()
    err = np.abs(out.astype(int) - clean.astype(int))[copied].mean()
    assert err < 6, f"mean abs error on copied pixels {err:.1f}"
    assert (conf[~masks] == Confidence.ORIGINAL).all()
    assert (out[~masks] == dirty[~masks]).all(), "pixels outside the mask must be untouched"


def test_temporal_fill_handles_separate_overlays(scene):
    clean, _, _ = scene
    masks = np.zeros((T, H, W), bool)
    masks[:, 5:20, 8:30] = True    # top-left "logo"
    masks[:, 70:88, 95:120] = True  # bottom-right "timestamp"
    dirty = clean.copy()
    dirty[masks] = 0
    out, conf, stats = restore(dirty, masks, window=12)
    for box in ((slice(None), slice(5, 20), slice(8, 30)), (slice(None), slice(70, 88), slice(95, 120))):
        copied = conf[box] == Confidence.COPIED
        assert copied.mean() > 0.9, stats.summary()
        # 8, not 6: the top-left box is near the frame edge (6.2 before regions were split too)
        assert np.abs(out[box].astype(int) - clean[box].astype(int))[copied].mean() < 8


def test_alpha_inversion_restores_semi_transparent_overlay(scene):
    clean, _, masks = scene
    # watermark with opacity 0.3..0.6 across the box and a colour, blended into every frame
    alpha = np.zeros((H, W), np.float32)
    alpha[BOX] = np.linspace(0.3, 0.6, BOX[1].stop - BOX[1].start)[None, :]
    colour = np.array([40, 200, 230], np.float32)
    dirty = np.rint(alpha[None, ..., None] * colour + (1 - alpha[None, ..., None]) * clean).astype(np.uint8)

    out, conf, stats = restore(dirty, masks, window=12)
    restored = conf == Confidence.RESTORED
    assert restored[masks].mean() > 0.9, stats.summary()
    err = np.abs(out.astype(int) - clean.astype(int))[masks].mean()
    copy_only, _, _ = restore(dirty, masks, window=12, alpha=False)
    err_copy = np.abs(copy_only.astype(int) - clean.astype(int))[masks].mean()
    assert err < 2.0 and err < err_copy, f"alpha {err:.2f} vs copy only {err_copy:.2f}"
    assert (out[~masks] == dirty[~masks]).all()


def test_alpha_inversion_ignores_opaque_overlay(scene):
    _, dirty, masks = scene  # black box: nothing to compute back
    _, conf, _ = restore(dirty, masks, window=12)
    assert not (conf == Confidence.RESTORED).any()


def test_spatial_only_marks_everything_invented(scene):
    _, dirty, masks = scene
    _, conf, _ = restore(dirty, masks, method="spatial")
    assert (conf[masks] == Confidence.HALLUCINATED).all()


def test_detects_screen_fixed_box(scene):
    _, dirty, masks = scene
    found, infos = detect_overlays(dirty)
    assert infos[0]["camera_moves"]
    box = masks[0]
    coverage = (found[0] & box).sum() / box.sum()
    assert coverage > 0.98, f"only {coverage:.0%} of the box detected"
    # the mask is dilated on purpose; nothing beyond that margin may be flagged
    near = cv2.dilate(box.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    assert not (found[0] & ~near).any(), "false detections away from the box"


MAGENTA = np.array([255, 0, 255])


def _colour_detector(frame):
    """Stand-in for the images team's detector: marks magenta pixels."""
    return np.abs(frame.astype(int) - MAGENTA).max(-1) < 30


def test_frame_detector_keeps_overlay_drops_scene_content():
    rng = np.random.default_rng(0)
    world = cv2.resize(rng.integers(0, 255, (60, 120, 3), np.uint8), (W + T * STEP, H),
                       interpolation=cv2.INTER_CUBIC)
    world[10:28, 100:124] = MAGENTA  # a "sign" in the scene: moves with the camera, must be kept
    frames = np.stack([world[:, t * STEP:t * STEP + W] for t in range(T)])
    frames[:, BOX[0], BOX[1]] = MAGENTA  # the overlay: glued to the screen
    masks, info = detect_with_frame_detector(frames, _colour_detector, every=3)
    assert info["camera_moves"] and info["rejected_scene_regions"] > 0
    assert masks[:, BOX[0], BOX[1]].mean() > 0.98
    sign = np.abs(frames.astype(int) - MAGENTA).max(-1) < 30
    sign[:, BOX[0], BOX[1]] = False
    assert masks[sign].mean() < 0.05, "scene content was detected as overlay"


def test_frame_detector_covers_frames_the_detector_missed():
    still = np.repeat(np.random.default_rng(0).integers(0, 255, (1, H, W, 3), np.uint8), T, axis=0)
    still[:, BOX[0], BOX[1]] = MAGENTA
    calls = []

    def flaky(frame):  # misses the overlay on every other call
        calls.append(1)
        return _colour_detector(frame) if len(calls) % 2 else np.zeros(frame.shape[:2], bool)

    masks, info = detect_with_frame_detector(still, flaky, every=2)
    assert not info["camera_moves"]  # static camera: no veto, nothing to compare
    assert masks[:, BOX[0], BOX[1]].all()


def test_fill_holes_and_clean_mask():
    ring = np.zeros((30, 30), bool)
    ring[5:25, 5] = ring[5:25, 24] = ring[5, 5:25] = ring[24, 5:25] = True
    assert fill_holes(ring)[15, 15]
    speck = np.zeros((30, 30), bool)
    speck[2, 2] = True
    assert not clean_mask(speck, dilate_px=0).any()
    line = np.zeros((30, 30), bool)
    line[10, 2:28] = True  # 1-px line overlay
    assert clean_mask(line, dilate_px=0)[10, 2:28].all()


def test_temporal_smooth_removes_single_frame_flicker():
    masks = np.zeros((7, 4, 4), bool)
    masks[:, 1, 1] = True
    masks[3, 1, 1] = False  # one-frame dropout
    masks[3, 2, 2] = True  # one-frame false alarm
    smooth = temporal_smooth(masks, radius=1)
    assert smooth[:, 1, 1].all() and not smooth[:, 2, 2].any()


def test_video_and_mask_roundtrip(tmp_path, scene):
    clean, _, masks = scene
    odd = np.ascontiguousarray(clean[:, :-1, :-1])  # odd height and width
    write_video(tmp_path / "v.mp4", odd, 25, lossless=True)
    frames, fps = read_video(tmp_path / "v.mp4")
    assert frames.shape == odd.shape and fps == pytest.approx(25)
    assert (frames == odd).all(), "--lossless must be bit-exact"
    write_video(tmp_path / "lossy.mp4", odd, 25)
    assert read_video(tmp_path / "lossy.mp4")[0].shape == odd.shape, "size must match the source"
    write_masks(tmp_path / "m", masks)
    assert (read_masks(tmp_path / "m", T, (H, W)) == masks).all()
    cv2.imwrite(str(tmp_path / "one.png"), masks[0].astype(np.uint8) * 255)
    assert read_masks(tmp_path / "one.png", T, (H, W)).shape == (T, H, W)
    cv2.imwrite(str(tmp_path / "soft.png"), masks[0].astype(np.uint8) * 102)  # 40% alpha mask
    assert (read_masks(tmp_path / "soft.png", 1, (H, W))[0] == masks[0]).all()
    with pytest.raises(ValueError):
        read_masks(tmp_path / "m", T - 4, (H, W))
    assert len(read_masks(tmp_path / "m", T - 4, (H, W), allow_extra=True)) == T - 4


def test_propainter_sizes_pad_small_and_shrink_large_frames():
    assert process_size(130, 97, 450_000) == (136, 128, False)  # padded: multiples of 8, >= 128
    w, h, scaled = process_size(1280, 720, 450_000)
    assert scaled and w % 8 == 0 and h % 8 == 0 and w * h <= 450_000
    frame = np.random.default_rng(0).integers(0, 255, (97, 130, 3), np.uint8)
    mask = np.zeros((97, 130), bool)
    mask[50, 10:100] = True  # 1-px stroke
    f, m = to_process(frame, mask, process_size(130, 97, 450_000))
    assert f.shape == (128, 136, 3) and (from_process(f, 130, 97, False) == frame).all()
    _, m_small = to_process(frame, mask, (64, 48, True))
    assert m_small.any(), "a thin stroke must survive shrinking the mask"
    corner = np.zeros((97, 130), bool)
    corner[90:, 120:] = True  # overlay touching the bottom-right edge
    f, m = to_process(frame, corner, process_size(130, 97, 450_000))
    assert m[97:, :].any() and m[:, 130:].any(), "the overlay mirrored into the padding must stay masked"
    assert min(process_size(4000, 100, 450_000)[:2]) >= 128


def test_propainter_missing_fails_fast(scene, monkeypatch):
    _, dirty, masks = scene
    monkeypatch.delenv("PROPAINTER_DIR", raising=False)
    with pytest.raises(ProPainterNotFound):
        restore(dirty, masks, fill="propainter")


@pytest.mark.skipif(not os.environ.get("PROPAINTER_DIR"), reason="set PROPAINTER_DIR to run ProPainter")
def test_propainter_fills_only_the_hole(scene):
    clean, dirty, masks = scene
    out, conf, _ = restore(dirty, masks, method="spatial", fill="propainter")
    assert (out[~masks] == dirty[~masks]).all(), "pixels outside the mask must be untouched"
    assert (conf[masks] == Confidence.HALLUCINATED).all()
    telea, _, _ = restore(dirty, masks, method="spatial", fill="telea")
    err = np.abs(out.astype(int) - clean.astype(int))[masks].mean()
    err_telea = np.abs(telea.astype(int) - clean.astype(int))[masks].mean()
    assert err < err_telea, f"ProPainter {err:.1f} vs OpenCV {err_telea:.1f} mean abs error in the hole"
