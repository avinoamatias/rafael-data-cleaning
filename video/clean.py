#!/usr/bin/env python3
"""Remove watermarks / text / blocks from a video.

Examples
  # masks given (e.g. by the dirtying team): folder of PNGs, one PNG, or a mask video
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4

  # detect the overlay automatically (needs camera motion)
  python clean.py dirty.mp4 -o out/clean.mp4 --save-mask out/masks

  # fill what no frame revealed with OpenCV instead of the images team's fixer (fast, no model)
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4 --fill telea

  # burned-in captions that change every moment (vclean/captions.py): masks from temporal cues,
  # one per caption; also cuts the video into shots (vclean/shots.py) and searches 90 frames each way
  python clean.py talk.mp4 -o out/clean.mp4 --captions temporal --category text
  # ... the same, with the images team's single-image detector deciding where text is
  python clean.py talk.mp4 -o out/clean.mp4 --captions detector --detector module:function --category text

  # ... or with a single-image model (see vclean/inpainter.py), e.g. the images team's fixer
  # (../dirty-images/mask_repair; one class per type: Opaque, Text, Watermark; vclean/mask_repair_fill.py)
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4 --inpainter vclean.mask_repair_fill:Text
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4 --inpainter path/to/fixer.py:fill

Outputs: the cleaned video, and optionally the mask used and a confidence map
(orange = computed back exactly, green = copied from other frames, red = invented by the fill stage).
Long videos are processed in chunks that fit --memory-gb, and written as they are done.
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vclean.align import Aligner  # noqa: E402
from vclean.detect import detect_overlays  # noqa: E402
from vclean.captions import CaptionOptions, temporal_caption_masks  # noqa: E402
from vclean.framedetect import detect_captions_with_frame_detector, detect_with_frame_detector, load_detector  # noqa: E402
from vclean.inpainter import load_inpainter  # noqa: E402
from vclean.mask import dilate_masks  # noqa: E402
from vclean.mask_repair_fill import CLASS_FOR_CATEGORY, clip_category  # noqa: E402
from vclean.restore import FILLS, RestoreStats, restore, visualise_confidence  # noqa: E402
from vclean.shots import find_cuts  # noqa: E402
from vclean.stream import BYTES_PER_PIXEL, MaskCountError, frames_that_fit, iter_chunks  # noqa: E402
from vclean.videoio import FrameReader, MaskReader, NpyWriter, VideoWriter, write_masks  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="video file or folder of frames")
    p.add_argument("-o", "--output", required=True, help="output video (.mp4) or folder for PNG frames")
    p.add_argument("--mask", help="masks: folder of PNGs, a single PNG (static overlay) or a mask video. "
                                  "Omit to detect automatically")
    p.add_argument("--mask-dilate", type=int, default=None,
                   help="grow given masks by N px to cover compression halos (default 2; 1 for --category "
                        "watermark, which scored higher with it, 8/12)")
    p.add_argument("--detector", help="single-image overlay detector to run per frame, as module:function "
                                      "or path/file.py:function (frame BGR uint8 -> HxW mask)")
    p.add_argument("--detector-every", type=int, default=5, help="run --detector on every N-th frame (default 5)")
    p.add_argument("--detector-threshold", type=float, default=None,
                   help="score from which --detector's float output is overlay (default: the detector's "
                        "own `threshold` attribute, as tuned by its team; else 0.5)")
    p.add_argument("--detect-window", type=int, default=None,
                   help="detect per block of N frames (overlays that move now and then). Default: whole clip")
    p.add_argument("--method", choices=["temporal", "spatial"], default="temporal",
                   help="temporal: copy from other frames, then fill the rest (default). "
                        "spatial: fill everything (a baseline, for comparison)")
    p.add_argument("--alpha", action=argparse.BooleanOptionalAction, default=False,
                   help="compute semi-transparent overlays back by alpha inversion before copying (default off: "
                        "copying alone scored higher on the dirtying team's moving-camera videos, 8/12)")
    p.add_argument("--fill", choices=FILLS, default="team",
                   help="fill remaining pixels with the images team's fixer (default), or OpenCV telea/ns "
                        "(fast, no model; blurrier on big holes)")
    p.add_argument("--category", choices=CLASS_FOR_CATEGORY,
                   help="overlay type for the team fixer: text, big (blocks, opaque marks) or watermark. "
                        "Read from the dirtying team's <category>/<static|moving>/ folders; needed otherwise")
    p.add_argument("--inpainter", help="fill with a single-image model instead of --fill: module:name or "
                                       "path/file.py:name, (frame BGR uint8, mask 0/255) -> frame; a class is "
                                       "instantiated without arguments")
    p.add_argument("--window", type=int, default=None,
                   help="how many frames back/forward to search (default 30; 90 with --captions: a caption "
                        "stays 0.5-2 s, and the background behind it shows in the frames around)")
    pc = p.add_argument_group("captions that change every moment, shot cuts")
    pc.add_argument("--captions", choices=["temporal", "detector"],
                    help="add masks of burned-in captions, one per caption (vclean/captions.py). temporal: from "
                         "temporal cues only (switches, the caption band), no text detector. detector: the "
                         "single-image --detector says where text is, the temporal cues say which of it is a "
                         "caption. Turns on --shot-cuts")
    pc.add_argument("--source-margin", type=int, default=0,
                    help="copy nothing from another frame's pixels this close (px) to that frame's own mask: its "
                         "caption's faint glow, which the mask does not cover, is not copied in as a ghost; "
                         "costs copying where captions are dense (default 0 = off)")
    pc.add_argument("--region-px", type=int, default=None,
                    help="check each copy per vertical strip this wide (px), not per whole hole: a wide caption "
                         "over a moving person is copied where the strip matches and left to --fill where it "
                         "does not, rather than copied whole from one frame with another pose; each strip also "
                         "matches its own exposure (default 24 with --captions, else 0 = per hole)")
    pc.add_argument("--captions-dilate", type=int, default=CaptionOptions.dilate_px,
                    help=f"grow caption masks by N px (default {CaptionOptions.dilate_px}: the images team's "
                         "fixer wants at most 1)")
    pc.add_argument("--motion-detect", action=argparse.BooleanOptionalAction, default=True,
                    help="with --captions: also run the motion-based detection of fixed overlays (a logo, a "
                         "tag), as without --mask (default on). It works only where the camera really moves "
                         "(vclean/detect.py: at least 6 camera positions 10 px apart in a shot); where it "
                         "does not (a tripod), that shot gets no motion-based mask, as every edge of the "
                         "scene stays put there too")
    pc.add_argument("--shot-cuts", action="store_true",
                    help="find shot cuts (vclean/shots.py) and work on each shot on its own: no aligning, "
                         "copying, reuse of a fill or motion-based detection across a cut")
    p.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    p.add_argument("--memory-gb", type=float, default=4.0,
                   help="RAM for the frames being processed; a longer video is processed in chunks "
                        "of that size, overlapping by --window frames (default 4)")
    p.add_argument("--save-mask", help="folder to write the mask used (PNG per frame)")
    p.add_argument("--save-confidence", help="video file or folder for the confidence visualisation")
    p.add_argument("--save-confidence-raw", help=".npy file with the raw confidence codes (T,H,W uint8)")
    p.add_argument("--lossless", action="store_true", help="lossless H.264 output (for evaluation)")
    args = p.parse_args(argv)
    if args.window is None:
        args.window = 90 if args.captions else 30
    if args.region_px is None:
        args.region_px = 24 if args.captions else 0
    if args.captions:
        args.shot_cuts = True
    if args.captions == "detector" and not args.detector:
        print("error: --captions detector needs --detector module:function", file=sys.stderr)
        return 2
    if args.captions == "temporal" and args.detector:
        print("warning: --detector is not used with --captions temporal (use --captions detector)", file=sys.stderr)
    category = args.category or clip_category(args.input)
    if args.mask_dilate is None:
        args.mask_dilate = 1 if category == "watermark" else 2
    if args.fill == "team" and not args.inpainter:
        if category is None:
            print("error: the images team's fixer needs the type of dirt: --category text|big|watermark "
                  "(or --fill telea)", file=sys.stderr)
            return 2
        print(f"single-image fill: images team's fixer, category={category}")
        args.inpainter = f"vclean.mask_repair_fill:{CLASS_FOR_CATEGORY[category]}"

    start = time.time()
    use_detector = args.captions == "detector" or (args.detector and not args.mask and not args.captions)
    detector = load_detector(args.detector) if use_detector else None
    try:
        inpainter = load_inpainter(args.inpainter) if args.inpainter else None  # loads the model now
    except (FileNotFoundError, ModuleNotFoundError) as e:  # before any slow work
        print(f"error: {e}", file=sys.stderr)
        return 2
    with ExitStack() as files:
        reader = files.enter_context(FrameReader(args.input, args.max_frames))
        h, w = reader.size
        fps = reader.fps
        n_hint = reader.count_hint
        print(f"input: {w}x{h} @ {fps:.1f} fps, {n_hint if n_hint else 'unknown number of'} frames")
        mask_reader = None
        if args.mask:
            mask_reader = files.enter_context(MaskReader(args.mask, (h, w)))
            n_masks = mask_reader.count
            if n_masks is not None and n_hint is not None and n_masks != n_hint \
                    and not (args.max_frames is not None and n_masks > n_hint):
                message = f"{n_masks} masks for {n_hint} frames in {args.mask}"
                if reader.count_exact:
                    print(f"error: {message}", file=sys.stderr)
                    return 2
                print(f"warning: {message} (frame count from the video's metadata)", file=sys.stderr)

        context = args.window
        capacity = frames_that_fit((h, w), args.memory_gb)
        if capacity < 3 * context:
            capacity = 3 * context
            print(f"warning: --memory-gb {args.memory_gb} holds fewer than {capacity} frames at {w}x{h}; "
                  f"using {capacity} (~{capacity * BYTES_PER_PIXEL * h * w / 1e9:.1f} GB). "
                  "A smaller --window needs less.", file=sys.stderr)
        chunked = n_hint is None or n_hint > capacity
        if chunked:
            print(f"processing in chunks of up to {capacity} frames ({context} shared with each neighbour) "
                  f"to stay within --memory-gb {args.memory_gb}")

        out = files.enter_context(VideoWriter(args.output, fps, lossless=args.lossless))
        vis = files.enter_context(VideoWriter(args.save_confidence, fps)) if args.save_confidence else None
        raw = files.enter_context(NpyWriter(args.save_confidence_raw)) if args.save_confidence_raw else None
        total = RestoreStats()
        known_steps: dict[int, np.ndarray | None] = {}  # frame t -> t+1, whole-video numbering
        motion_windows = [0, 0]  # with camera motion, all
        decided_cuts: dict[int, bool] = {}  # step t -> t+1 (whole video) -> shot cut? (--shot-cuts)
        caption_known: dict = {}  # band, colour, shadow learned by an earlier chunk (--captions)
        chunks = iter_chunks(reader, capacity, context, mask_reader)
        while True:
            try:
                chunk = next(chunks, None)
            except MaskCountError as e:
                print(f"error: {e} (output so far is in {args.output})", file=sys.stderr)
                return 2
            if chunk is None:
                break
            a, b = chunk.core_range
            where = f"frames {a}-{b - 1}: " if chunked else ""
            frames = chunk.frames
            cuts = _cuts(frames, chunk, decided_cuts, where) if args.shot_cuts else []
            detected = chunk.masks is None and not (args.captions and not args.motion_detect)
            if chunk.masks is not None:
                masks = dilate_masks(chunk.masks, args.mask_dilate)
            elif not detected:
                masks = np.zeros(frames.shape[:3], bool)
            else:
                masks = _detect(frames, args, None if args.captions else detector, where, motion_windows, cuts)
            if args.captions:
                captions = _captions(frames, args, detector, where, cuts, caption_known)
                if detected:
                    masks = _with_captions(masks, captions, where)
                masks = masks | captions
            # camera steps between frames shared with the previous chunk are known already
            steps = {t - chunk.first: h for t, h in known_steps.items()
                     if chunk.first <= t < chunk.first + len(frames) - 1}
            aligner = Aligner(frames, masks, steps={**dict.fromkeys(cuts), **steps})
            restored, confidence, stats = restore(frames, masks, method=args.method, window=args.window,
                                                  fill=args.fill, alpha=args.alpha, first_frame=chunk.first,
                                                  targets=range(chunk.keep.start, chunk.keep.stop),
                                                  aligner=aligner, inpainter=inpainter, category=category,
                                                  cuts=cuts, source_margin=args.source_margin,
                                                  region_px=args.region_px)
            if args.method == "temporal":
                known_steps = {chunk.first + t: h for t, h in enumerate(aligner.steps)}
            del aligner
            keep = chunk.keep
            _add(total, stats, notes=not chunked)  # chunked: notes are in each chunk's line
            if chunked:
                print(where + stats.summary())
            out.write(restored[keep])
            if args.save_mask:
                write_masks(args.save_mask, masks[keep], first=a)
            if vis is not None:
                vis.write(visualise_confidence(restored[keep], confidence[keep]))
            if raw is not None:
                raw.write(confidence[keep])
            del restored, confidence, masks
        n_frames = reader.count
        extra = mask_reader.remaining() if mask_reader is not None and args.max_frames is None else 0

    if extra:
        print(f"warning: {args.mask} has {extra} more masks than the video has frames", file=sys.stderr)
    if not args.mask and motion_windows[0] == 0 and detector is None and not args.captions:
        print("warning: no camera motion found, so motion-based detection has no evidence. "
              "Pass --mask or --detector.", file=sys.stderr)
    print(total.summary())
    print(f"done: {n_frames} frames in {time.time() - start:.1f}s -> {args.output}")
    return 0


def _cuts(frames: np.ndarray, chunk, decided: dict[int, bool], where: str) -> list[int]:
    """Shot cuts of a chunk (chunk numbering). `decided` holds the steps (whole-video numbering) of
    earlier chunks, cut or not: a step shared with the previous chunk keeps its decision there.
    The steps of this chunk are added to it."""
    found = set(find_cuts(frames))
    cuts = []
    for t in range(len(frames) - 1):
        cut = decided.setdefault(chunk.first + t, t in found)
        if cut:
            cuts.append(t)
    core = [t + chunk.first for t in cuts if chunk.core_range[0] <= t + chunk.first < chunk.core_range[1]]
    if core:
        print(f"{where}shot cuts after frames {', '.join(map(str, core))}")
    return cuts


def _captions(frames: np.ndarray, args: argparse.Namespace, detector, where: str, cuts: list[int],
              known: dict | None = None) -> np.ndarray:
    """Caption masks for a chunk (--captions). known: what earlier chunks learned (band, colour,
    shadow); a chunk with too few switches to learn the band itself uses it. Updated here."""
    options = CaptionOptions(dilate_px=args.captions_dilate)
    if args.captions == "detector":
        masks, info = detect_captions_with_frame_detector(frames, detector, cuts, args.detector_threshold, options,
                                                          known)
        how = f"--detector ({info.get('detector_runs', 0)} runs, threshold {info['threshold']:.2f})"
    else:
        masks, info = temporal_caption_masks(frames, cuts, options, known)
        how = "temporal cues"
    if known is not None and info.get("learned_here"):
        known.update({k: info.get(k) for k in ("band", "colour", "shadow_px")})
    if info["band"] is not None and not info.get("learned_here", True):
        how += ", strip learned in an earlier chunk"
    if info["band"] is None:
        print(f"{where}captions ({how}): none found (no strip where the picture switches again and again)")
    else:
        print(f"{where}captions ({how}): rows {info['band'][0]}-{info['band'][1] - 1}, {len(info['switches'])} "
              f"switches, {info['frames_with_captions']}/{len(frames)} frames with a caption mask, "
              f"{masks.mean() * 100:.2f}% of pixels")
    return masks


def _with_captions(motion: np.ndarray, captions: np.ndarray, where: str, grow: int = 3,
                   share: float = 0.5) -> np.ndarray:
    """The motion-based masks, with the pieces that are the changing captions kept only in the
    frames where a caption shows.

    A caption stays put on the screen while it is shown, so the motion test takes the captions
    of a window (and the box behind them, if any) for one fixed overlay, and masks it in every
    frame, also where no caption shows. A piece of the motion-based mask that lies for at least
    `share` of it within `grow` px of a caption mask (of any frame of the chunk) is kept only in
    the frames whose caption mask comes within `grow` px of it: there it covers what the caption
    masks miss (the box behind boxed captions), between captions it goes. A fixed logo or tag
    elsewhere stays in every frame."""
    if not motion.any() or not captions.any():
        return motion
    kernel = np.ones((2 * grow + 1,) * 2, np.uint8)
    near = cv2.dilate(captions.any(axis=0).astype(np.uint8), kernel) > 0
    out = motion.copy()
    done: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    pieces = set()
    for t in range(len(motion)):
        if not motion[t].any():
            continue
        key = np.packbits(motion[t]).tobytes()  # the frames of a window share one mask
        if key not in done:
            n, labels = cv2.connectedComponents(motion[t].astype(np.uint8), connectivity=8)
            area = np.bincount(labels.ravel(), minlength=n)
            inside = np.bincount(labels[near], minlength=n)
            caption = inside >= share * area
            caption[0] = False
            pieces.update((key, i) for i in np.flatnonzero(caption))
            done[key] = labels, caption
        labels, caption = done[key]
        if caption.any():
            shown = np.zeros_like(caption)
            shown[labels[cv2.dilate(captions[t].astype(np.uint8), kernel) > 0]] = True
            out[t] = motion[t] & ~(caption & ~shown)[labels]
    if pieces:
        print(f"{where}motion-based detection: {len(pieces)} pieces are the captions (with a box behind them, "
              f"if any), kept only in frames with a caption; {out.mean() * 100:.2f}% of pixels remain")
    return out


def _detect(frames: np.ndarray, args: argparse.Namespace, detector, where: str, motion_windows: list[int],
            cuts: list[int] | None = None) -> np.ndarray:
    """Overlay masks for a chunk: motion-based detection, plus --detector if given."""
    masks, infos = detect_overlays(frames, window=args.detect_window, cuts=cuts)
    moving = sum(i["camera_moves"] for i in infos)
    motion_windows[0] += moving
    motion_windows[1] += len(infos)
    print(f"{where}motion-based detection: {masks.mean() * 100:.2f}% of pixels "
          f"({moving}/{len(infos)} windows had camera motion)")
    if detector is not None:
        found, info = detect_with_frame_detector(frames, detector, every=args.detector_every,
                                                 threshold=args.detector_threshold)
        print(f"{where}--detector on {len(info['sampled_frames'])} frames (threshold {info['threshold']:.2f}): "
              f"{found.mean() * 100:.2f}% of pixels, "
              f"{info['rejected_scene_regions']} regions dropped as part of the scene")
        masks |= found
    return masks


def _add(total: RestoreStats, stats: RestoreStats, notes: bool = True) -> None:
    """Add one chunk's results (its core frames only) to `total`."""
    total.masked_px += stats.masked_px
    total.restored_px += stats.restored_px
    total.copied_px += stats.copied_px
    total.hallucinated_px += stats.hallucinated_px
    for stage, seconds in stats.seconds.items():
        total.seconds[stage] = total.seconds.get(stage, 0.0) + seconds
    if notes:
        total.notes += stats.notes


if __name__ == "__main__":
    raise SystemExit(main())
