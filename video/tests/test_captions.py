"""Captions that change every moment, and shot cuts: tests on small synthetic clips built here.

The clip: a static camera on a textured scene with a person-like blob drifting across, text
printed on the wall at the top (scene content: it must stay), and white captions with a dark
shadow at the bottom that switch every few frames, sometimes leaving no caption. A second shot
with another scene follows a cut.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vclean.captions import CaptionOptions, detector_caption_masks, temporal_caption_masks  # noqa: E402
from vclean.inpainter import inpaint_frames  # noqa: E402
from vclean.restore import Confidence, restore  # noqa: E402
from vclean.shots import find_cuts, shot_ranges  # noqa: E402
from vclean.videoio import read_video, write_masks, write_video  # noqa: E402

import clean  # noqa: E402

H, W = 120, 200
WORDS = ["HELLO", "", "WORLD", "ABOUT", "", "VIDEO", "TEXT", "CLEAN", "", "MOVE", "SHOT"]
PER_WORD = 7          # frames per caption
CUT = 41              # step 41: frames 0-41 are shot 1, 42- shot 2
CAPTION_Y = 100       # text baseline
WALL = (slice(8, 30), slice(20, 150))


def _scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(40, 200, (12, 20, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)


def _caption_layer(word: str) -> tuple[np.ndarray, np.ndarray]:
    """(white letters, dark shadow) masks of one caption."""
    letters = np.zeros((H, W), np.uint8)
    if word:
        size = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(letters, word, ((W - size[0]) // 2, CAPTION_Y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    shadow = cv2.dilate(letters, np.ones((5, 5), np.uint8)) > 0
    return letters > 0, shadow & (letters == 0)


@pytest.fixture(scope="module")
def talk():
    """(dirty frames, true caption masks (letters + shadow), wall text mask, caption word per frame)."""
    t_count = len(WORDS) * PER_WORD
    frames, truth, words = [], [], []
    wall = np.zeros((H, W), bool)
    for t in range(t_count):
        shot = 0 if t <= CUT else 1
        f = _scene(shot).copy()
        # a "person" drifting slowly through the middle
        cx = 60 + t % 40
        cv2.ellipse(f, (cx, 70), (14, 30), 0, 0, 360, (30, 60, 90), -1)
        if shot == 0:  # text printed on the wall: part of the scene, the same all along the shot
            layer = np.zeros((H, W), np.uint8)
            cv2.putText(layer, "WALL TXT", (24, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
            f[layer > 0] = 250
            wall = layer > 0
        word = WORDS[t // PER_WORD]
        letters, shadow = _caption_layer(word)
        f[shadow] = (f[shadow] * 0.35).astype(np.uint8)
        f[letters] = (252, 254, 255)
        frames.append(f)
        truth.append(letters | shadow)
        words.append(word)
    return np.stack(frames), np.stack(truth), wall, words


def test_cut_found_but_not_a_pan():
    rng = np.random.default_rng(1)
    world = cv2.resize(rng.integers(0, 255, (30, 60, 3), np.uint8), (W + 40 * 4, H), interpolation=cv2.INTER_CUBIC)
    pan = np.stack([world[:, 4 * t:4 * t + W] for t in range(40)])
    assert find_cuts(pan) == [], "a camera pan is not a cut"
    other = np.stack([_scene(7)] * 20)
    assert find_cuts(np.concatenate([pan[:20], other])) == [19]
    assert [(r.start, r.stop) for r in shot_ranges(40, [19])] == [(0, 20), (20, 40)]


def test_temporal_captions_follow_each_caption_and_keep_the_wall(talk):
    frames, truth, wall, words = talk
    cuts = find_cuts(frames)
    assert cuts == [CUT]
    masks, info = temporal_caption_masks(frames, cuts)
    y0, y1 = info["band"]
    assert y0 <= CAPTION_Y - 20 and y1 >= CAPTION_Y + 4 and y0 > WALL[0].stop, "the band is the caption strip"
    assert not masks[:, :y0].any() and not masks[:, y1:].any()
    assert not (masks & wall).any(), "text that stays all along the shot is not a caption"
    # every caption pixel is covered, in every frame (the union around switches only adds)
    assert (masks | ~truth).all(), f"{(truth & ~masks).sum()} caption pixels left out"
    # away from the switches, the mask is that caption's only: little beyond letters + shadow + 1 px
    for t in range(len(frames)):
        near_switch = t % PER_WORD in (0, PER_WORD - 1)
        if near_switch:
            continue
        grown = cv2.dilate(truth[t].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        extra = masks[t] & ~grown
        assert extra.sum() <= 0.05 * max(truth[t].sum(), 1), f"frame {t} ({words[t]!r}): {extra.sum()} extra px"
        if not words[t]:
            assert not masks[t].any(), f"frame {t} has no caption"


def test_captions_get_both_masks_at_a_switch(talk):
    frames, truth, _, _ = talk
    masks, info = temporal_caption_masks(frames, find_cuts(frames))
    t = 2 * PER_WORD + PER_WORD - 1  # last frame of "WORLD", "ABOUT" follows
    assert (masks[t] | ~truth[t + 1]).all() and (masks[t + 1] | ~truth[t]).all()
    assert t in info["switches"]


def test_detector_captions_drop_text_that_does_not_switch(talk):
    frames, truth, wall, _ = talk
    calls = []

    def detect(t):  # a perfect single-image text detector: captions and the wall alike
        calls.append(t)
        found = truth[t].copy()
        if t <= CUT:
            found |= wall
        return found

    masks, info = detector_caption_masks(frames, detect, find_cuts(frames), CaptionOptions(dilate_px=0))
    assert not (masks & wall).any(), "the wall's text never switches: not a caption"
    assert (masks | ~truth).mean() > 0.995
    assert len(calls) == info["detector_runs"] < len(frames)


def test_no_captions_no_band():
    still = np.repeat(_scene(3)[None], 30, axis=0)
    masks, info = temporal_caption_masks(still)
    assert info["band"] is None and not masks.any()


class _Counter:
    """Fills a hole with a value that tells which run filled it."""

    def __init__(self):
        self.runs = 0

    def __call__(self, frame, mask):
        self.runs += 1
        out = frame.copy()
        out[mask > 0] = self.runs
        return out


def test_fill_reuse_follows_the_hole_and_stops_at_cuts():
    frames = np.repeat(_scene(2)[None], 9, axis=0)
    holes = np.zeros((9, H, W), bool)
    holes[0:3, 90:100, 40:80] = True    # caption A
    holes[3:6, 90:100, 60:120] = True   # caption B
    holes[6:9, 90:100, 40:80] = True    # A again
    counter = _Counter()
    out, runs = inpaint_frames(frames, holes, counter)
    assert runs == 3, "a new run whenever the hole changes"
    values = [set(np.unique(out[t][holes[t]])) for t in range(9)]
    assert values[0] == values[1] == values[2] == {1} and values[3] == values[5] == {2} and values[6] == {3}
    same = np.repeat(holes[:1], 9, axis=0)
    assert inpaint_frames(frames, same, _Counter())[1] == 1
    assert inpaint_frames(frames, same, _Counter(), cuts=[4])[1] == 2, "no fill reused across a shot cut"


def test_restore_does_not_copy_across_a_cut():
    a = np.repeat(_scene(4)[None], 6, axis=0)
    frames = np.concatenate([a, a])  # the same view in both shots: copying would pass every test
    masks = np.zeros(frames.shape[:3], bool)
    masks[:6, 40:60, 40:80] = True   # shot 1: the hole is never uncovered there
    masks[6:, 40:60, 100:140] = True
    _, conf, _ = restore(frames, masks, fill="telea", alpha=False)
    assert (conf[:6][masks[:6]] == Confidence.COPIED).all(), "without a cut, shot 2 is copied from"
    _, conf, stats = restore(frames, masks, fill="telea", alpha=False, cuts=[5])
    assert not (conf == Confidence.COPIED).any() and any("shot cuts" in n for n in stats.notes)


def test_propainter_runs_each_shot_alone(monkeypatch):
    from vclean import propainter
    runs = []

    def fake_run(repo, frames, masks, options):
        runs.append(len(frames))
        out = frames.copy()
        out[masks] = 7
        return out

    monkeypatch.setattr(propainter, "find_propainter", lambda d=None: Path("."))
    monkeypatch.setattr(propainter, "_run", fake_run)
    frames = np.zeros((30, 16, 16, 3), np.uint8)
    masks = np.zeros((30, 16, 16), bool)
    masks[:, 4:8, 4:8] = True
    options = propainter.ProPainterOptions(chunk=8, context=3)
    out = propainter.propainter_fill(frames, masks, options, cuts=[11, 19])
    assert (out[masks] == 7).all() and not out[~masks].any()
    # shots 0-11, 12-19, 20-29; chunks of 8 inside each, context only from the same shot
    assert runs == [11, 7, 8, 10, 5]
    runs.clear()
    propainter.propainter_fill(frames, masks, options)
    assert runs == [11, 14, 14, 9], "without cuts: as before"


def test_cli_captions_end_to_end_in_chunks(tmp_path, talk):
    frames, truth, wall, _ = talk
    write_video(tmp_path / "in", frames, 25)
    out = tmp_path / "o"
    args = [str(tmp_path / "in"), "--captions", "temporal", "--fill", "telea", "--window", "10",
            "--save-confidence-raw", str(out / "c.npy"), "--save-mask", str(out / "m")]
    assert clean.main(args + ["-o", str(out / "one"), "--memory-gb", "1"]) == 0
    one, conf = read_video(out / "one")[0], np.load(out / "c.npy")
    assert one.shape == frames.shape
    changed = conf > 0
    assert (changed | ~truth).all(), "every caption pixel is replaced"
    assert (one[~changed] == frames[~changed]).all() and not changed[:, WALL[0], WALL[1]].any()
    left = np.abs(one.astype(int) - 252)[truth].mean()
    assert left > 60, "no white caption left"
    # in chunks of 33 frames (10 shared with each neighbour): the same masks
    assert clean.main(args + ["-o", str(out / "chunks"), "--memory-gb", str(33 * 14 * H * W / 1e9)]) == 0
    assert (np.load(out / "c.npy") > 0).sum() > 0.9 * changed.sum()


def test_cli_shot_cuts_change_nothing_without_cuts(tmp_path):
    rng = np.random.default_rng(1)
    world = cv2.resize(rng.integers(0, 255, (30, 60, 3), np.uint8), (W + 16 * 3, H), interpolation=cv2.INTER_CUBIC)
    frames = np.stack([world[:, 3 * t:3 * t + W] for t in range(16)])
    masks = np.zeros(frames.shape[:3], bool)
    masks[:, 40:60, 50:90] = True
    frames[masks] = 0
    write_video(tmp_path / "in", frames, 25)
    write_masks(tmp_path / "m", masks)
    results = []
    for extra in ([], ["--shot-cuts"]):
        o = tmp_path / ("cuts" if extra else "plain")
        assert clean.main([str(tmp_path / "in"), "--mask", str(tmp_path / "m"), "-o", str(o / "v"),
                           "--fill", "telea", "--save-confidence-raw", str(o / "c.npy"), *extra]) == 0
        results.append((read_video(o / "v")[0], np.load(o / "c.npy")))
    assert (results[0][0] == results[1][0]).all() and (results[0][1] == results[1][1]).all()


def test_cli_per_frame_masks_that_change(tmp_path, talk):
    """A mask per frame from elsewhere (--mask folder), e.g. a caption mask: copying, filling and
    chunks work when the hole changes every few frames."""
    frames, truth, _, _ = talk
    masks = truth[:42]  # shot 1 only
    write_video(tmp_path / "in", frames[:42], 25)
    write_masks(tmp_path / "m", masks)
    results = {}
    for name, memory in (("one", "1"), ("chunks", str(20 * 14 * H * W / 1e9))):
        o = tmp_path / name
        assert clean.main([str(tmp_path / "in"), "--mask", str(tmp_path / "m"), "-o", str(o / "v"), "--window", "6",
                           "--fill", "telea", "--no-alpha", "--memory-gb", memory,
                           "--save-confidence-raw", str(o / "c.npy")]) == 0
        results[name] = (read_video(o / "v")[0], np.load(o / "c.npy"))
    (one, c1), (chunks, c2) = results["one"], results["chunks"]
    assert (c1 == c2).all() and (c1 == Confidence.COPIED).sum() > 0.5 * (c1 > 0).sum()
    assert np.abs(one.astype(int) - chunks.astype(int)).max() <= 1


def test_a_thin_letter_next_to_the_caption_is_added_but_not_what_is_off_the_line():
    from vclean.captions import _neighbour_letters
    kept = np.zeros((60, 120), bool)
    kept[20:40, 20:34] = True   # two letters found from their switches
    kept[20:40, 46:60] = True
    cand = kept.copy()
    cand[22:40, 38:41] = True   # a thin letter between them, over a moving background (no switch of its own)
    cand[2:10, 62:80] = True    # something white above the line
    cand[5:58, 64:67] = True    # something taller than the letters
    cand[20:40, 90:93] = True   # far from the caption
    changed = np.ones_like(kept)
    out = _neighbour_letters(kept, cand, changed, CaptionOptions())
    assert out[22:40, 38:41].all() and not out[2:10, 62:80].any() and not out[5:58, 64:67].any()
    assert not out[20:40, 90:93].any()
    # the same thin piece where the picture did not change from the neighbouring segment: not added
    assert not _neighbour_letters(kept, cand, np.zeros_like(kept), CaptionOptions())[22:40, 38:41].any()


def test_source_margin_leaves_out_the_glow_around_another_frame_caption():
    from vclean.restore import temporal_fill
    scene = _scene(5)[:60, :80]
    frames = np.stack([scene] * 3).copy()
    masks = np.zeros((3, 60, 80), bool)
    masks[1, 20:30, 20:40] = True            # frame 1: a caption to fill
    frames[1][masks[1]] = 255
    for t in (0, 2):                         # frames 0 and 2: another caption just beside it, with a faint glow
        masks[t, 20:30, 42:60] = True
        frames[t][masks[t]] = 255
        frames[t, 18:32, 36:42] = np.clip(scene[18:32, 36:42].astype(int) + 8, 0, 255)  # not under its mask
    out, filled = temporal_fill(frames, masks, window=2)
    assert filled[1, 20:30, 20:40].all()
    assert (out[1, 20:30, 36:40].astype(int) - scene[20:30, 36:40] >= 7).all(), "the glow is copied in: a ghost"
    out, filled = temporal_fill(frames, masks, window=2, source_margin=6)
    assert filled[1, 20:30, 20:30].all() and not filled[1, 20:30, 36:40].any()  # left to the fill instead
    assert (out[1][filled[1]] == scene[filled[1]]).all()


def test_a_white_end_card_is_not_a_caption(talk):
    frames, truth, _, _ = talk
    clip = frames[:42].copy()                # shot 1: captions over a picture ...
    clip[35:] = 252                          # ... then the picture turns white (an end card) and stays so
    masks, info = temporal_caption_masks(clip, [])
    assert info["band"] is not None and info.get("bright_segments", 0) >= 1
    assert not masks[38:].any(), "nothing to remove on a white card"
    assert (masks[:33] | ~truth[:33]).all(), "the captions before it are still found"


def test_region_px_does_not_copy_a_moved_person_into_a_wide_caption():
    from vclean.restore import temporal_fill
    scene = _scene(6)[:60, :120]
    frames = np.stack([scene] * 3).copy()
    frames[1, :, 50:66] = 30                 # a person in the middle of frame 1 ...
    frames[0, :, 82:98] = 30                 # ... who stands elsewhere in the frames around it
    frames[2, :, 82:98] = 30
    masks = np.zeros((3, 60, 120), bool)
    masks[1, 25:35, 10:110] = True           # one wide caption line across the wall and the person
    frames[1][masks[1]] = 255
    from vclean.align import Aligner
    still = Aligner(frames, masks, steps={0: np.eye(3), 1: np.eye(3)})  # a tripod: the camera does not move
    out, filled = temporal_fill(frames, masks, window=2, aligner=still)
    assert filled[1, 25:35, 52:64].all() and np.abs(out[1, 25:35, 52:64].astype(int) - 30).mean() > 40, \
        "per hole: the wall of another frame is copied over the person"
    out, filled = temporal_fill(frames, masks, window=2, aligner=still, region_px=16)
    assert not filled[1, 25:35, 52:64].any() and not filled[1, 25:35, 84:96].any()  # left to the fill
    assert filled[1, 25:35, 10:40].all() and (out[1, 25:35, 10:40] == scene[25:35, 10:40]).all()
