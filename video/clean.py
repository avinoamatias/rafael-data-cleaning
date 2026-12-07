#!/usr/bin/env python3
"""Remove watermarks / text / blocks from a video.

Examples
  # masks given (e.g. by the dirtying team): folder of PNGs, one PNG, or a mask video
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4

  # detect the overlay automatically (needs camera motion)
  python clean.py dirty.mp4 -o out/clean.mp4 --save-mask out/masks

  # fill what no frame revealed with ProPainter (GPU; needs PROPAINTER_DIR, see vclean/propainter.py)
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4 --fill propainter

Outputs: the cleaned video, and optionally the mask used and a confidence map
(orange = computed back exactly, green = copied from other frames, red = invented by the fill stage).
"""
from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vclean.detect import detect_overlays  # noqa: E402
from vclean.framedetect import detect_with_frame_detector, load_detector  # noqa: E402
from vclean.mask import dilate_masks  # noqa: E402
from vclean.propainter import ProPainterNotFound, ProPainterOptions, find_propainter  # noqa: E402
from vclean.restore import FILLS, restore, visualise_confidence  # noqa: E402
from vclean.videoio import read_masks, read_video, write_masks, write_video  # noqa: E402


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
    p.add_argument("--detect-window", type=int, default=None,
                   help="detect per block of N frames (overlays that move now and then). Default: whole clip")
    p.add_argument("--method", choices=["temporal", "spatial"], default="temporal",
                   help="temporal: copy from other frames, then fill the rest (default). "
                        "spatial: fill everything (e.g. ProPainter alone, for comparison)")
    p.add_argument("--no-alpha", action="store_true",
                   help="do not undo semi-transparent overlays by alpha inversion (on by default with temporal)")
    p.add_argument("--fill", choices=FILLS, default="telea",
                   help="what invents the pixels no frame revealed: OpenCV telea/ns (CPU, fast) "
                        "or propainter (GPU). Default telea")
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
    p.add_argument("--save-mask", help="folder to write the mask used (PNG per frame)")
    p.add_argument("--save-confidence", help="video/folder for the confidence visualisation")
    p.add_argument("--save-confidence-raw", help=".npy file with the raw confidence codes (T,H,W uint8)")
    p.add_argument("--lossless", action="store_true", help="lossless H.264 output (for evaluation)")
    args = p.parse_args(argv)
    if args.fill == "propainter":
        try:
            find_propainter(args.propainter_dir)  # before any slow work
        except ProPainterNotFound as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    start = time.time()
    frames, fps = read_video(args.input, args.max_frames)
    t_count, h, w = frames.shape[:3]
    print(f"read {t_count} frames {w}x{h} @ {fps:.1f} fps")

    if args.mask:
        masks = read_masks(args.mask, t_count, (h, w), allow_extra=args.max_frames is not None)
        masks = dilate_masks(masks, args.mask_dilate)
        print(f"masks loaded: {masks.mean() * 100:.2f}% of pixels")
    else:
        masks, infos = detect_overlays(frames, window=args.detect_window)
        moving = sum(i["camera_moves"] for i in infos)
        print(f"motion-based detection: {masks.mean() * 100:.2f}% of pixels "
              f"({moving}/{len(infos)} windows had camera motion)")
        if args.detector:
            found, info = detect_with_frame_detector(frames, load_detector(args.detector), every=args.detector_every)
            print(f"--detector on {len(info['sampled_frames'])} frames: {found.mean() * 100:.2f}% of pixels, "
                  f"{info['rejected_scene_regions']} regions dropped as part of the scene")
            masks |= found
        elif moving == 0:
            print("warning: no camera motion found, so motion-based detection has no evidence. "
                  "Pass --mask or --detector.", file=sys.stderr)

    propainter = ProPainterOptions(directory=args.propainter_dir, python=args.propainter_python,
                                   fp16=not args.propainter_fp32, max_pixels=args.propainter_max_pixels,
                                   chunk=args.propainter_chunk, extra_args=tuple(shlex.split(args.propainter_args)))
    try:
        restored, confidence, stats = restore(frames, masks, method=args.method, window=args.window,
                                              fill=args.fill, propainter=propainter, alpha=not args.no_alpha)
    except ProPainterNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(stats.summary())

    write_video(args.output, restored, fps, lossless=args.lossless)
    if args.save_mask:
        write_masks(args.save_mask, masks)
    if args.save_confidence:
        write_video(args.save_confidence, visualise_confidence(restored, confidence), fps)
    if args.save_confidence_raw:
        Path(args.save_confidence_raw).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_confidence_raw, confidence)
    print(f"done in {time.time() - start:.1f}s -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
