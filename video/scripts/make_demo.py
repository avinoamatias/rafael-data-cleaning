"""Before/after demo video and still for one cleaned clip: a 2x2 grid with labels.

    1. dirty input                      2. cleaned (ours)
    3. where each pixel came from       4. per-frame inpainting (OpenCV, for comparison)

Panel 3 tints the cleaned frame with the confidence map written by
`clean.py --save-confidence-raw`: orange = computed back (alpha inversion), green = copied
from another frame, red = invented. Panel 4 needs the overlay mask (--mask) and is the
naive approach: OpenCV Telea on every frame on its own (mask grown by 1 px, radius 3).
Without --mask the grid is 1x3.

    python video/scripts/make_demo.py --dirty $D/dirty.mp4 --cleaned outputs/gt/text_moving.mp4 \\
        --confidence outputs/gt/text_moving_conf.npy --mask $D/mask.png \\
        -o outputs/demo/text_moving.mp4 --still outputs/demo/text_moving.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vclean.restore import visualise_confidence  # noqa: E402
from vclean.videoio import VideoWriter  # noqa: E402

LEGEND = [((0, 140, 255), "computed back"), ((0, 200, 0), "copied from other frames"), ((0, 0, 255), "invented")]


HEADER = 46  # px above each panel: title, and the colour legend under panel 3's title


def label(img: np.ndarray, text: str, legend: bool = False) -> np.ndarray:
    """The panel with a header bar on top (so no label covers the picture)."""
    bar = np.zeros((HEADER, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if legend:
        x = 8
        for colour, name in LEGEND:
            cv2.rectangle(bar, (x, 28), (x + 12, 40), colour, -1)
            cv2.putText(bar, name, (x + 18, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            x += 18 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0] + 16
    return np.vstack([bar, img])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirty", required=True, help="the dirty input video")
    p.add_argument("--cleaned", required=True, help="our output video")
    p.add_argument("--confidence", required=True, help=".npy from clean.py --save-confidence-raw")
    p.add_argument("--mask", help="overlay mask PNG (same for all frames): adds the per-frame OpenCV panel")
    p.add_argument("-o", "--output", required=True, help="demo video (.mp4)")
    p.add_argument("--still", help="also write one grid frame as PNG (for slides)")
    p.add_argument("--still-frame", type=int, default=None, help="frame for --still (default: the middle one)")
    args = p.parse_args(argv)

    conf = np.load(args.confidence, mmap_mode="r")
    mask = None
    if args.mask:
        m = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        mask = cv2.dilate((m > 127).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    a, b = cv2.VideoCapture(args.dirty), cv2.VideoCapture(args.cleaned)
    fps = a.get(cv2.CAP_PROP_FPS) or 25.0
    still_at = args.still_frame if args.still_frame is not None else len(conf) // 2
    with VideoWriter(args.output, fps) as out:
        t = 0
        while t < len(conf):
            ok1, dirty = a.read()
            ok2, cleaned = b.read()
            if not (ok1 and ok2):
                break
            panels = [label(dirty, "1. dirty input"), label(cleaned, "2. cleaned (ours)"),
                      label(visualise_confidence(cleaned[None], np.asarray(conf[t])[None])[0],
                            "3. where each pixel came from", legend=True)]
            if mask is not None:
                naive = cv2.inpaint(dirty, mask, 3, cv2.INPAINT_TELEA)
                panels.append(label(naive, "4. per-frame inpainting (OpenCV)"))
                grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
            else:
                grid = np.hstack(panels)
            out.write(grid[None])
            if args.still and t == still_at:
                Path(args.still).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(args.still, grid)
            t += 1
    print(f"{t} frames -> {args.output}" + (f", still (frame {still_at}) -> {args.still}" if args.still else ""))


if __name__ == "__main__":
    main()
