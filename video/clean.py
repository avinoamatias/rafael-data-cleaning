#!/usr/bin/env python3
"""Remove watermarks / text / blocks from a video.

Examples
  # masks given (e.g. by the dirtying team): folder of PNGs, one PNG, or a mask video
  python clean.py dirty.mp4 --mask masks/ -o out/clean.mp4

  # detect the overlay automatically (needs camera motion)
  python clean.py dirty.mp4 -o out/clean.mp4 --save-mask out/masks

Outputs: the cleaned video, and optionally the mask used and a confidence map
(green = copied from other frames, red = invented by inpainting).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vclean.detect import detect_overlays  # noqa: E402
from vclean.mask import dilate_masks  # noqa: E402
from vclean.restore import restore, visualise_confidence  # noqa: E402
from vclean.videoio import read_masks, read_video, write_masks, write_video  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="video file or folder of frames")
    p.add_argument("-o", "--output", required=True, help="output video (.mp4) or folder for PNG frames")
    p.add_argument("--mask", help="masks: folder of PNGs, a single PNG (static overlay) or a mask video. "
                                  "Omit to detect automatically")
    p.add_argument("--mask-dilate", type=int, default=2,
                   help="grow given masks by N px to cover compression halos (default 2)")
    p.add_argument("--detect-window", type=int, default=None,
                   help="detect per block of N frames (overlays that move now and then). Default: whole clip")
    p.add_argument("--method", choices=["temporal", "spatial"], default="temporal",
                   help="temporal: copy from other frames, then inpaint the rest (default). spatial: inpaint only")
    p.add_argument("--window", type=int, default=30, help="how many frames back/forward to search (default 30)")
    p.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    p.add_argument("--save-mask", help="folder to write the mask used (PNG per frame)")
    p.add_argument("--save-confidence", help="video/folder for the confidence visualisation")
    p.add_argument("--save-confidence-raw", help=".npy file with the raw confidence codes (T,H,W uint8)")
    p.add_argument("--lossless", action="store_true", help="lossless H.264 output (for evaluation)")
    args = p.parse_args(argv)

    start = time.time()
    frames, fps = read_video(args.input, args.max_frames)
    t_count, h, w = frames.shape[:3]
    print(f"read {t_count} frames {w}x{h} @ {fps:.1f} fps")

    if args.mask:
        masks = dilate_masks(read_masks(args.mask, t_count, (h, w)), args.mask_dilate)
        print(f"masks loaded: {masks.mean() * 100:.2f}% of pixels")
    else:
        masks, infos = detect_overlays(frames, window=args.detect_window)
        moving = sum(i["camera_moves"] for i in infos)
        print(f"detected overlay: {masks.mean() * 100:.2f}% of pixels "
              f"({moving}/{len(infos)} windows had camera motion)")
        if moving == 0:
            print("warning: no camera motion found, so automatic detection has no evidence. "
                  "Pass --mask.", file=sys.stderr)

    restored, confidence, stats = restore(frames, masks, method=args.method, window=args.window)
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
