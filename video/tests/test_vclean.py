"""Unit tests on tiny in-memory arrays (no video files needed).

Fixture: a textured scene panned across by the camera, with a black square that
stays fixed on screen - the simplest case the pipeline must get right.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vclean.align import Aligner  # noqa: E402
from vclean.detect import detect_overlays, detect_static_overlay  # noqa: E402
from vclean.framedetect import detect_with_frame_detector  # noqa: E402
from vclean.inpainter import inpaint_frames, load_inpainter  # noqa: E402
from vclean.mask import clean_mask, fill_holes, temporal_smooth  # noqa: E402
from vclean.restore import Confidence, restore  # noqa: E402
from vclean.stream import iter_chunks  # noqa: E402
from vclean.videoio import FrameReader, MaskReader, read_masks, read_video, write_masks, write_video  # noqa: E402

import clean  # noqa: E402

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
    # a later chunk given the steps it shares with this one does not estimate them again
    part = Aligner(clean[8:], steps={t - 8: h for t, h in enumerate(al.steps) if t >= 8})
    assert np.allclose(part.homography(0, 4), al.homography(8, 12))
    assert not part._features, "known steps must not be estimated again"


def test_aligner_does_not_drift_at_hd_resolution():
    # composed steps add up their errors: a 0.07 px bias per step at 720p was 1 px after 15
    # frames, enough for copying to reject far neighbours (coarse ECC only, before the fine pass)
    h, w, step, t_count = 720, 1280, 2, 16
    rng = np.random.default_rng(0)
    world = cv2.resize(rng.integers(0, 255, (h // 4, w // 3, 3), np.uint8), (w + step * t_count, h),
                       interpolation=cv2.INTER_CUBIC)
    frames = np.stack([world[:, step * t:step * t + w] for t in range(t_count)])
    al = Aligner(frames)
    ys, xs = np.mgrid[0:h:16, 0:w:16]
    pts = np.stack([xs.ravel(), ys.ravel()], -1).astype(np.float32).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(pts, al.homography(t_count - 1, 0))
    assert np.linalg.norm(moved - (pts + [(t_count - 1) * step, 0]), axis=-1).mean() < 0.3


def test_aligner_splits_at_scene_cut(scene):
    clean, _, _ = scene
    other = np.random.default_rng(1).integers(0, 255, clean.shape, np.uint8)
    al = Aligner(np.concatenate([clean[:8], other[:4]]))
    assert al.failed_steps()[0] == 7
    assert al.homography(2, 9) is None
    assert al.homography(0, 7) is not None


def test_temporal_fill_recovers_real_pixels(scene):
    clean, dirty, masks = scene
    out, conf, stats = restore(dirty, masks, method="temporal", window=12, fill="telea")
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
    out, conf, stats = restore(dirty, masks, window=12, fill="telea")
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

    out, conf, stats = restore(dirty, masks, window=12, fill="telea")
    restored = conf == Confidence.RESTORED
    assert restored[masks].mean() > 0.9, stats.summary()
    err = np.abs(out.astype(int) - clean.astype(int))[masks].mean()
    copy_only, _, _ = restore(dirty, masks, window=12, alpha=False, fill="telea")
    err_copy = np.abs(copy_only.astype(int) - clean.astype(int))[masks].mean()
    assert err < 2.0 and err < err_copy, f"alpha {err:.2f} vs copy only {err_copy:.2f}"
    assert (out[~masks] == dirty[~masks]).all()


def test_alpha_inversion_ignores_opaque_overlay(scene):
    _, dirty, masks = scene  # black box: nothing to compute back
    _, conf, _ = restore(dirty, masks, window=12, fill="telea")
    assert not (conf == Confidence.RESTORED).any()


def test_spatial_only_marks_everything_invented(scene):
    _, dirty, masks = scene
    _, conf, _ = restore(dirty, masks, method="spatial", fill="telea")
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


def test_a_still_camera_gives_no_motion_based_mask(scene):
    """A tripod shot (the camera jitters by a pixel or two): every edge of the scene stays put,
    so the motion test has nothing to tell overlay from scene, and marks nothing."""
    _, dirty, _ = scene
    rng = np.random.default_rng(5)
    still = np.stack([np.roll(dirty[0], int(rng.integers(-1, 2)), axis=1) for _ in range(40)])
    found, infos = detect_overlays(still)
    assert not infos[0]["camera_moves"] and not found.any()


def test_a_motion_the_frames_do_not_show_is_not_used():
    """The aligner reports a motion (it followed a person) while the background stays put: the
    warp does not explain the frames, so the pair is not evidence that the scene is an overlay."""
    from vclean.detect import motion_overlay_score

    class Shifted:  # reports a 6 px pan between any two frames
        def homography(self, t, s):
            return np.array([[1, 0, 6.0 * (s - t) / 4], [0, 1, 0], [0, 0, 1]])

    rng = np.random.default_rng(6)
    still = cv2.resize(rng.integers(0, 255, (24, 32, 3), np.uint8), (128, 96), interpolation=cv2.INTER_CUBIC)
    noise = rng.integers(-2, 3, (20, *still.shape))  # sensor noise: the screen difference is not zero
    frames = np.clip(still.astype(int) + noise, 0, 255).astype(np.uint8)
    score, pairs = motion_overlay_score(frames, aligner=Shifted())
    assert pairs == 0 and not score.any()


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


def test_frame_detector_cuts_scores_at_the_detectors_own_threshold():
    still = np.repeat(np.random.default_rng(0).integers(0, 255, (1, H, W, 3), np.uint8), T, axis=0)

    class Scores:  # like a network: probabilities, and the threshold tuned on validation
        threshold = 0.35

        def __call__(self, frame):
            p = np.full(frame.shape[:2], 0.1, np.float32)
            p[BOX[0], BOX[1]] = 0.4  # above its own threshold, below 0.5
            return p

    masks, info = detect_with_frame_detector(still, Scores(), every=2)
    assert info["threshold"] == 0.35 and masks[:, BOX[0], BOX[1]].all()
    masks, info = detect_with_frame_detector(still, Scores(), every=2, threshold=0.5)  # --detector-threshold
    assert not masks.any()
    masks, info = detect_with_frame_detector(still, lambda f: Scores()(f), every=2)  # no attribute: 0.5
    assert info["threshold"] == 0.5 and not masks.any()


class _OpenCVInpainter:
    """Stand-in for the images team's single-image fixer, same interface. It also scribbles
    outside the hole, which the cascade must drop."""

    def __init__(self):
        self.calls = 0

    def __call__(self, frame, mask):
        assert frame.dtype == np.uint8 and frame.shape[2] == 3 and frame.flags.c_contiguous
        assert mask.dtype == np.uint8 and mask.shape == frame.shape[:2] and set(np.unique(mask)) <= {0, 255}
        self.calls += 1
        out = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
        out[mask == 0] //= 2
        return out


def test_inpainter_fills_only_the_hole(scene):
    clean, dirty, masks = scene
    model = _OpenCVInpainter()
    out, conf, stats = restore(dirty, masks, method="spatial", inpainter=model)
    assert (out[~masks] == dirty[~masks]).all(), "pixels outside the mask must be untouched"
    assert (conf[masks] == Confidence.HALLUCINATED).all() and stats.hallucinated_px == masks.sum()
    assert model.calls == T  # the camera moves: every frame is filled on its own
    err = np.abs(out.astype(int) - clean.astype(int))[masks].mean()
    assert err < np.abs(dirty.astype(int) - clean.astype(int))[masks].mean() / 2
    with pytest.raises(ValueError):  # ProPainter is gone: its licence is for non-commercial use only
        restore(dirty, masks, fill="propainter", inpainter=model)


def test_inpainter_reuses_its_fill_while_the_view_does_not_change():
    still = np.repeat(np.random.default_rng(0).integers(0, 255, (1, H, W, 3), np.uint8), T, axis=0)
    noise = np.random.default_rng(1).integers(-3, 4, still.shape)  # compression noise
    frames = np.clip(still.astype(int) + noise, 0, 255).astype(np.uint8)
    frames[10:] = np.clip(frames[10:].astype(int) + 40, 0, 255)  # the light changes at frame 10
    holes = np.zeros((T, H, W), bool)
    holes[:, BOX[0], BOX[1]] = True
    holes[5] = False  # nothing left to fill in this frame
    model = _OpenCVInpainter()
    out, runs = inpaint_frames(frames, holes, model)
    assert runs == model.calls == 2, "one run per view: frames 0-9 and 10-15"
    assert (out[1:10][holes[1:10]] == np.repeat(out[0][None], 9, 0)[holes[1:10]]).all(), "no flicker"
    assert (out[~holes] == frames[~holes]).all() and (out[5] == frames[5]).all()
    _, runs = inpaint_frames(frames, holes, _OpenCVInpainter(), reuse=False)
    assert runs == T - 1


def test_load_inpainter_instantiates_a_class(tmp_path):
    (tmp_path / "fake_backend.py").write_text(
        "import cv2\n"
        "class Backend:\n"
        "    def __call__(self, img, mask):\n"
        "        return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)\n")
    model = load_inpainter(f"{tmp_path / 'fake_backend.py'}:Backend")
    assert type(model).__name__ == "Backend" and callable(model)


def _fixer_available() -> bool:
    from vclean import mask_repair_fill
    try:
        mask_repair_fill.dirty_images_dir()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.parametrize("folder,override,value", [("big", None, 1), ("text", None, 2),
                                                   ("text", "watermark", 3), ("unknown", None, None)])
def test_default_cli_routes_spatial_fill_to_team(tmp_path, monkeypatch, folder, override, value):
    from vclean import mask_repair_fill

    calls = []

    class Pipeline:
        last_report = {}

        def repair(self, frame, classes):
            calls.append(classes.copy())
            return np.full_like(frame, 83)

    monkeypatch.setattr(mask_repair_fill, "pipeline", Pipeline)
    frames = np.zeros((3, H, W, 3), np.uint8)
    masks = np.zeros((3, H, W), bool)
    masks[:, BOX[0], BOX[1]] = True
    src, msk = _as_folders(tmp_path / folder / "moving", frames, masks)
    out = tmp_path / "out"
    args = [str(src), "--mask", str(msk), "--mask-dilate", "0", "--method", "spatial", "-o", str(out)]
    if override:
        args.extend(["--category", override])
    if value is None:  # no type in the folders and none given: an error, not a guess
        assert clean.main(args) == 2 and not calls
        return
    assert clean.main(args) == 0
    assert len(calls) == 1  # identical frames reuse the team's first fill
    np.testing.assert_array_equal(calls[0], masks[0] * value)
    result, _ = read_video(out)
    assert (result[masks] == 83).all() and (result[~masks] == 0).all()


def test_no_holes_needs_no_team_model(monkeypatch):
    from vclean import mask_repair_fill

    def unexpected_load():
        pytest.fail("a fully restored clip must not load the image model")

    monkeypatch.setattr(mask_repair_fill, "pipeline", unexpected_load)
    frames = np.zeros((2, H, W, 3), np.uint8)
    restored, _, _ = restore(frames, np.zeros(frames.shape[:3], bool), method="spatial")
    np.testing.assert_array_equal(restored, frames)


@pytest.mark.skipif(not _fixer_available(), reason="clone dirty-images next to this repo (the images team's fixer)")
def test_images_team_fixer_as_the_fill_stage(monkeypatch):
    from vclean import mask_repair_fill
    monkeypatch.setenv("MASK_REPAIR_BACKEND", "opencv")  # no weights needed
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # write nothing into the images team's repo
    rng = np.random.default_rng(0)
    still = np.repeat(cv2.GaussianBlur(rng.integers(0, 255, (1, H, W, 3), np.uint8)[0], (0, 0), 3)[None],
                      T, axis=0)
    masks = np.zeros((T, H, W), bool)
    masks[:, BOX[0], BOX[1]] = True
    for name, dirt in (("Opaque", 0), ("Text", 255)):
        dirty = still.copy()
        dirty[masks] = dirt
        model = load_inpainter(f"vclean.mask_repair_fill:{name}")
        out, conf, stats = restore(dirty, masks, inpainter=model)
        assert (out[~masks] == dirty[~masks]).all(), "pixels outside the mask must be untouched"
        assert (conf[masks] == Confidence.HALLUCINATED).all()
        assert model.runs == 1, "a static view is filled once"
        err = np.abs(out.astype(int) - still.astype(int))[masks].mean()
        assert err < np.abs(dirty.astype(int) - still.astype(int))[masks].mean() / 3
        assert any("images team's fixer (opencv" in n for n in stats.notes)
    # a semi-transparent watermark reaches the fixer's own computing back (their synthetic case)
    from mask_repair.smoke_test import make_synthetic_case
    truth, dirty, class_map = make_synthetic_case(240, 540)
    mark = class_map == 3
    dirty[class_map != 3] = truth[class_map != 3]  # the watermark only
    model = mask_repair_fill.Watermark()
    out = model(dirty, mark.astype(np.uint8) * 255)
    assert (out[~mark] == dirty[~mark]).all()
    err = np.abs(out.astype(int) - truth.astype(int))[mark].mean()
    assert err < np.abs(dirty.astype(int) - truth.astype(int))[mark].mean() / 2
    assert model.totals["wm_inverted"] > 0 and "computed back" in model.summary()


def test_fill_holes_and_clean_mask():
    ring = np.zeros((60, 60), bool)  # a box outline, 9% of the frame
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


def test_lossless_without_ffmpeg_fails_instead_of_writing_lossy(tmp_path, scene, monkeypatch):
    monkeypatch.setattr("vclean.videoio.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        write_video(tmp_path / "v.mp4", scene[0], 25, lossless=True)
    write_video(tmp_path / "lossy.mp4", scene[0], 25)  # without --lossless, OpenCV's writer still does


def _as_folders(tmp_path, frames, masks):
    write_video(tmp_path / "in", frames, 25)  # PNG folder: lossless, exact frame count
    write_masks(tmp_path / "masks", masks)
    return tmp_path / "in", tmp_path / "masks"


def test_chunks_cover_every_frame_once_with_context(tmp_path, scene):
    _, dirty, masks = scene
    src, msk = _as_folders(tmp_path, dirty, masks)
    with FrameReader(src) as frames, MaskReader(msk, (H, W)) as mask_reader:
        cores = []
        for chunk in iter_chunks(frames, capacity=7, context=2, masks=mask_reader):
            a, b = chunk.core_range
            cores.append((a, b))
            n = len(chunk.frames)
            assert (chunk.frames == dirty[chunk.first:chunk.first + n]).all()
            assert (chunk.masks == masks[chunk.first:chunk.first + n]).all()
            assert a - chunk.first >= min(2, a) and chunk.first + n - b >= min(2, T - b), "context on both sides"
    assert cores[0][0] == 0 and cores[-1][1] == T and len(cores) > 1
    assert all(prev[1] == nxt[0] for prev, nxt in zip(cores, cores[1:])), "cores are contiguous"


def test_cli_in_chunks_matches_one_pass(tmp_path, scene):
    _, dirty, masks = scene
    src, msk = _as_folders(tmp_path, dirty, masks)
    results = {}
    for name, memory in (("one", "1"), ("chunks", "0.00155")):  # 0.00155 GB = 9 frames of 128x96
        out = tmp_path / name
        # copying must match exactly; alpha is left out: its opacity is fitted per chunk, by design
        assert clean.main([str(src), "--mask", str(msk), "-o", str(out / "v"), "--window", "3", "--no-alpha",
                           "--fill", "telea", "--memory-gb", memory, "--save-confidence-raw", str(out / "c.npy")]) == 0
        results[name] = (read_video(out / "v")[0], np.load(out / "c.npy"))
    (one, conf_one), (chunks, conf_chunks) = results["one"], results["chunks"]
    assert one.shape == chunks.shape == dirty.shape and conf_one.shape == masks.shape
    assert (conf_one == conf_chunks).all()
    assert (conf_one == Confidence.COPIED).any()
    assert np.abs(one.astype(int) - chunks.astype(int)).max() <= 1


def test_cli_in_chunks_detects_and_writes_every_output(tmp_path, scene):
    _, dirty, masks = scene
    src, _ = _as_folders(tmp_path, dirty, masks)
    o = tmp_path / "o"
    assert clean.main([str(src), "-o", str(o / "v.mp4"), "--window", "3", "--memory-gb", "0.00155",
                       "--fill", "telea", "--save-mask", str(o / "m"), "--save-confidence", str(o / "c.mp4"),
                       "--save-confidence-raw", str(o / "c.npy")]) == 0
    assert read_video(o / "v.mp4")[0].shape == dirty.shape
    assert read_video(o / "c.mp4")[0].shape == dirty.shape
    found = read_masks(o / "m", T, (H, W))
    assert np.load(o / "c.npy").shape == (T, H, W)
    assert (found & masks).sum() / masks.sum() > 0.9, "the box is detected in every chunk"


def test_cli_inpainter_on_a_static_camera(tmp_path):
    still = np.repeat(np.random.default_rng(0).integers(0, 255, (1, H, W, 3), np.uint8), T, axis=0)
    masks = np.zeros((T, H, W), bool)
    masks[:, BOX[0], BOX[1]] = True
    dirty = still.copy()
    dirty[masks] = 0
    src, msk = _as_folders(tmp_path, dirty, masks)
    (tmp_path / "cli_backend.py").write_text(
        "import cv2\n"
        "def fill(img, mask):\n"
        "    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)\n")
    spec = f"{tmp_path / 'cli_backend.py'}:fill"
    assert clean.main([str(src), "--mask", str(msk), "-o", str(tmp_path / "v"), "--inpainter", spec,
                       "--save-confidence-raw", str(tmp_path / "c.npy")]) == 0
    out = read_video(tmp_path / "v")[0]
    grown = np.load(tmp_path / "c.npy") > 0  # the mask grown by --mask-dilate
    assert grown[masks].all() and (np.load(tmp_path / "c.npy")[grown] == Confidence.HALLUCINATED).all()
    assert (out[~grown] == dirty[~grown]).all()
    assert (out == out[0]).all(), "a static view gets the same fill in every frame"


def test_app_cleans_with_a_painted_mask(tmp_path, scene, monkeypatch):
    import app  # the demo UI; its processing needs no gradio

    _, dirty, masks = scene
    monkeypatch.setattr("vclean.mask_repair_fill.Text", _OpenCVInpainter)
    write_video(tmp_path / "dirty.mp4", dirty, 25)
    painted = np.zeros((H, W, 4), np.uint8)  # an editor layer: RGBA strokes
    painted[masks[0]] = (255, 0, 255, 255)
    mask = app.painted_mask({"background": dirty[0], "layers": [painted]})
    assert (mask == masks[0]).all() and app.painted_mask({"layers": []}) is None
    out, grid, vis, text = app.clean_video(str(tmp_path / "dirty.mp4"), mask, workdir=tmp_path / "w", category="text")
    cleaned = read_video(out)[0]
    assert cleaned.shape == dirty.shape and read_video(vis)[0].shape == dirty.shape
    from make_demo import HEADER
    assert read_video(grid)[0].shape == (T, 2 * (H + HEADER), 2 * W, 3), "2x2: dirty, cleaned, sources, OpenCV"
    assert "copied from other frames" in text
    err = np.abs(cleaned.astype(int) - dirty.astype(int))[masks].mean()
    assert err > 20, "the black box was replaced"


def test_cli_rejects_mask_count_mismatch(tmp_path, scene):
    _, dirty, masks = scene
    src, _ = _as_folders(tmp_path, dirty, masks)
    write_masks(tmp_path / "short", masks[:-2])
    assert clean.main([str(src), "--mask", str(tmp_path / "short"), "-o", str(tmp_path / "o")]) == 2
    write_video(tmp_path / "short.mp4", masks[:-2], 25, lossless=True)  # a mask video: count known only at its end
    write_video(tmp_path / "clip.mp4", dirty, 25, lossless=True)
    assert clean.main([str(tmp_path / "clip.mp4"), "--mask", str(tmp_path / "short.mp4"),
                       "-o", str(tmp_path / "o2")]) == 2


def test_fill_holes_fills_a_box_outline_but_not_a_line_along_the_borders():
    box = np.zeros((60, 80), bool)
    box[10:30, 10:40] = True
    box[12:28, 12:38] = False  # an outline
    assert fill_holes(box)[10:30, 10:40].all()
    border = np.zeros((60, 80), bool)
    border[[0, -1], :] = border[:, [0, -1]] = True
    assert not fill_holes(border)[1:-1, 1:-1].any(), "an overlay does not enclose most of the frame"


def test_a_zoom_over_a_clean_scene_leaves_no_line_along_the_borders():
    # warping mixes the black outside the frame into its edge pixels, which then looked fixed to
    # the screen; filled as a hole, that masked the whole frame (video 1's end card)
    rng = np.random.default_rng(3)
    world = np.full((300, 400, 3), 250, np.uint8)  # an end card: a logo on white
    world[110:190, 150:250] = cv2.GaussianBlur(rng.integers(0, 255, (80, 100, 3), np.uint8), (0, 0), 1.5)
    frames = []
    for t in range(24):
        s = 1 + 0.012 * t  # a slow zoom
        hom = np.array([[s, 0, 200 * (1 - s)], [0, s, 150 * (1 - s)], [0, 0, 1]], np.float32)
        frames.append(cv2.warpPerspective(world, hom, (400, 300), flags=cv2.INTER_LINEAR)[60:240, 80:320])
    mask, info = detect_static_overlay(np.stack(frames), min_positions=0)
    assert info["motion_pairs"] > 0
    assert mask.mean() < 0.02, f"{mask.mean():.1%} of a clean scene masked"


def _team_unet_available() -> bool:
    from vclean import mask_repair_fill
    try:
        import segmentation_models_pytorch  # noqa: F401
        import torch  # noqa: F401
        mask_repair_fill.dirty_images_dir()
        return True
    except (ImportError, FileNotFoundError):
        return False


@pytest.mark.skipif(not _team_unet_available(), reason="needs torch, segmentation_models_pytorch and dirty-images")
def test_a_unet_of_the_images_team_runs_as_the_detector(tmp_path, monkeypatch):
    import torch
    from vclean import mask_repair_fill, team_detector

    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # write nothing into their repo
    monkeypatch.syspath_prepend(str(mask_repair_fill.dirty_images_dir()))
    from detection.configs import get_config
    from detection.model import Detector, save_checkpoint

    monkeypatch.setenv("DIRTY_CHECKPOINTS", str(tmp_path))
    monkeypatch.setenv("DETECTOR_DEVICE", "cpu")
    with pytest.raises(FileNotFoundError, match="DIRTY_CHECKPOINTS"):
        team_detector.TeamUNet("text").threshold
    torch.manual_seed(0)  # untrained weights: only the plumbing is tested
    save_checkpoint(tmp_path / "text" / "best.pt", Detector(get_config("text", encoder="resnet18"), pretrained=False),
                    0.42, {"config": {**get_config("text", encoder="resnet18").to_dict(), "target_class": 2}})
    detector = team_detector.TeamUNet("text")  # a branch-only config field (type2's target_class) is dropped
    frames = np.random.default_rng(0).integers(0, 255, (4, H, W, 3), np.uint8)
    prob = detector(frames[0])
    assert prob.shape == (H, W) and prob.dtype == np.float32 and 0 <= prob.min() <= prob.max() <= 1
    masks, info = detect_with_frame_detector(frames, detector, every=2)
    assert info["threshold"] == pytest.approx(0.42), "the threshold tuned by their team, from the checkpoint"
    assert masks.shape == (4, H, W) and masks.dtype == bool


def test_the_fixer_switches_are_on_by_default_and_none_turns_them_off(monkeypatch):
    from vclean import mask_repair_fill
    monkeypatch.delenv("MASK_REPAIR_OPTIONS", raising=False)
    assert set(mask_repair_fill.settings()[3]) == set(mask_repair_fill.DEFAULT_OPTIONS.split(","))
    monkeypatch.setenv("MASK_REPAIR_OPTIONS", "none")
    assert mask_repair_fill.settings()[3] == ()
    monkeypatch.setenv("MASK_REPAIR_OPTIONS", "wm_thin_strokes")
    assert mask_repair_fill.settings()[3] == ("wm_thin_strokes",)
