#!/usr/bin/env python3
"""Remove watermarks / text / blocks from a video.

Examples
  # masks given (e.g. by the dirtying team): folder of PNGs, one PNG, or a mask video
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4

  # detect the overlay automatically (needs camera motion)
  python clean.py dirty.mp4 -o out/clean.mp4 --save-mask out/masks

  # fill what no frame revealed with ProPainter (GPU; needs PROPAINTER_DIR, see vclean/propainter.py)
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4 --fill propainter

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
import shlex
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vclean.align import Aligner  # noqa: E402
from vclean.detect import detect_overlays  # noqa: E402
from vclean.framedetect import detect_with_frame_detector, load_detector  # noqa: E402
from vclean.inpainter import load_inpainter  # noqa: E402
from vclean.mask import dilate_masks  # noqa: E402
from vclean.mask_repair_fill import CLASS_FOR_CATEGORY, clip_category  # noqa: E402
from vclean.propainter import ProPainterNotFound, ProPainterOptions, find_propainter  # noqa: E402
from vclean.restore import FILLS, RestoreStats, restore, visualise_confidence  # noqa: E402
from vclean.stream import BYTES_PER_PIXEL, MaskCountError, frames_that_fit, iter_chunks  # noqa: E402
from vclean.videoio import FrameReader, MaskReader, NpyWriter, VideoWriter, write_masks  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="video file or folder of frames")
    p.add_argument("-o", "--output", required=True, help="output video (.mp4) or folder for PNG frames")
    p.add_argument("--mask", help="masks: folder of PNGs, a single PNG (static overlay) or a mask video. "
                                  "Omit to detect automatically")
    p.add_argument("--mask-dilate", type=int, default=2,
                   help="grow given masks by N px to cover compression halos (default 2)")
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
                        "spatial: fill everything (e.g. ProPainter alone, for comparison)")
    p.add_argument("--no-alpha", action="store_true",
                   help="do not undo semi-transparent overlays by alpha inversion (on by default with temporal)")
    p.add_argument("--fill", choices=FILLS, default="team",
                   help="fill remaining pixels with the images team's fixer (default), OpenCV telea/ns "
                        "for comparisons, or ProPainter (GPU)")
    p.add_argument("--category", choices=CLASS_FOR_CATEGORY,
                   help="overlay type for the team fixer: text, big (blocks, opaque marks) or watermark. "
                        "Read from the dirtying team's <category>/<static|moving>/ folders; needed otherwise")
    p.add_argument("--inpainter", help="fill with a single-image model instead of --fill: module:name or "
                                       "path/file.py:name, (frame BGR uint8, mask 0/255) -> frame; a class is "
                                       "instantiated without arguments")
    pp = p.add_argument_group("ProPainter (--fill propainter)")
    pp.add_argument("--propainter-dir", help="clone of github.com/sczhou/ProPainter (default: $PROPAINTER_DIR)")
    pp.add_argument("--propainter-python", help="python with ProPainter's requirements (default: $PROPAINTER_PYTHON or this one)")
    pp.add_argument("--propainter-max-pixels", type=int, default=ProPainterOptions.max_pixels,
                    help="process larger frames downscaled to fit GPU memory "
                         f"(default {ProPainterOptions.max_pixels:,}: a 16 GB T4)")
    pp.add_argument("--propainter-chunk", type=int, default=ProPainterOptions.chunk,
                    help=f"frames per ProPainter run (default {ProPainterOptions.chunk})")
    pp.add_argument("--propainter-fp32", action="store_true", help="full precision (twice the memory)")
    pp.add_argument("--propainter-args", default="",
                    help='extra arguments for inference_propainter.py, e.g. "--neighbor_length 6"')
    p.add_argument("--window", type=int, default=30, help="how many frames back/forward to search (default 30)")
    p.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    p.add_argument("--memory-gb", type=float, default=4.0,
                   help="RAM for the frames being processed; a longer video is processed in chunks "
                        "of that size, overlapping by --window frames (default 4)")
    p.add_argument("--save-mask", help="folder to write the mask used (PNG per frame)")
    p.add_argument("--save-confidence", help="video/folder for the confidence visualisation")
    p.add_argument("--save-confidence-raw", help=".npy file with the raw confidence codes (T,H,W uint8)")
    p.add_argument("--lossless", action="store_true", help="lossless H.264 output (for evaluation)")
    args = p.parse_args(argv)
    category = args.category or clip_category(args.input)
    if args.inpainter and args.fill == "propainter":
        print("error: --inpainter replaces --fill: give one of them", file=sys.stderr)
        return 2
    if args.fill == "team" and not args.inpainter:
        if category is None:
            print("error: the images team's fixer needs the type of dirt: --category text|big|watermark "
                  "(or --fill telea/propainter)", file=sys.stderr)
            return 2
        print(f"single-image fill: images team's fixer, category={category}")
        args.inpainter = f"vclean.mask_repair_fill:{CLASS_FOR_CATEGORY[category]}"
    if args.fill == "propainter":
        try:
            find_propainter(args.propainter_dir)  # before any slow work
        except ProPainterNotFound as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    start = time.time()
    propainter = ProPainterOptions(directory=args.propainter_dir, python=args.propainter_python,
                                   fp16=not args.propainter_fp32, max_pixels=args.propainter_max_pixels,
                                   chunk=args.propainter_chunk, extra_args=tuple(shlex.split(args.propainter_args)))
    detector = load_detector(args.detector) if args.detector and not args.mask else None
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
            if chunk.masks is not None:
                masks = dilate_masks(chunk.masks, args.mask_dilate)
            else:
                masks = _detect(frames, args, detector, where, motion_windows)
            # camera steps between frames shared with the previous chunk are known already
            aligner = Aligner(frames, masks, steps={t - chunk.first: h for t, h in known_steps.items()
                                                    if chunk.first <= t < chunk.first + len(frames) - 1})
            try:
                restored, confidence, stats = restore(frames, masks, method=args.method, window=args.window,
                                                      fill=args.fill, propainter=propainter,
                                                      alpha=not args.no_alpha, first_frame=chunk.first,
                                                      targets=range(chunk.keep.start, chunk.keep.stop),
                                                      aligner=aligner, inpainter=inpainter, category=category)
            except ProPainterNotFound as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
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
    if not args.mask and motion_windows[0] == 0 and detector is None:
        print("warning: no camera motion found, so motion-based detection has no evidence. "
              "Pass --mask or --detector.", file=sys.stderr)
    print(total.summary())
    print(f"done: {n_frames} frames in {time.time() - start:.1f}s -> {args.output}")
    return 0


def _detect(frames: np.ndarray, args: argparse.Namespace, detector, where: str, motion_windows: list[int]) -> np.ndarray:
    """Overlay masks for a chunk: motion-based detection, plus --detector if given."""
    masks, infos = detect_overlays(frames, window=args.detect_window)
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
