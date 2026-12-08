"""Review of a captions run (clean.py --captions): before/after video, and zoomed stills of the caption strip.

    python video/scripts/captions_review.py --dirty talk.mp4 --cleaned out/talk.mp4 \\
        --confidence out/talk_conf.npy -o out/talk_review.mp4 --zoom out/talk_band.png --rows 380-460

The video is make_demo.py's 1x3 grid (input, output, where each pixel came from: green copied
from other frames, red invented), with the input's sound. The still shows the caption strip
(--rows; default: the rows the confidence map ever changed) of a few frames, enlarged:
input above, output in the middle, the confidence map below.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_demo import main as make_demo  # noqa: E402
from vclean.restore import visualise_confidence  # noqa: E402


def read_frames(path: str, wanted: set[int]) -> dict[int, np.ndarray]:
    cap, out, t = cv2.VideoCapture(path), {}, 0
    last = max(wanted)
    while t <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if t in wanted:
            out[t] = frame
        t += 1
    cap.release()
    return out


def band_still(dirty: str, cleaned: str, conf: np.ndarray, rows: tuple[int, int], frames: list[int],
               scale: float = 2.0, cols: int = 3) -> np.ndarray:
    a, b = read_frames(dirty, set(frames)), read_frames(cleaned, set(frames))
    y0, y1 = rows
    tiles = []
    for t in frames:
        if t not in a or t not in b:
            continue
        vis = visualise_confidence(b[t][None], np.asarray(conf[t])[None])[0]
        tile = np.vstack([a[t][y0:y1], b[t][y0:y1], vis[y0:y1]])
        tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"frame {t}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        tile = cv2.copyMakeBorder(tile, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirty", required=True)
    p.add_argument("--cleaned", required=True)
    p.add_argument("--confidence", required=True, help=".npy from clean.py --save-confidence-raw")
    p.add_argument("-o", "--output", help="before/after video (.mp4)")
    p.add_argument("--zoom", help="PNG with the caption strip of a few frames, enlarged")
    p.add_argument("--rows", help="y0-y1 of the strip (default: the rows the confidence map ever changed)")
    p.add_argument("--frames", help="comma-separated frames for --zoom (default: 9 spread over the clip)")
    args = p.parse_args(argv)

    conf = np.load(args.confidence, mmap_mode="r")
    if args.output:
        silent = Path(args.output).with_suffix(".silent.mp4")
        make_demo(["--dirty", args.dirty, "--cleaned", args.cleaned, "--confidence", args.confidence,
                   "-o", str(silent)])
        if shutil.which("ffmpeg"):  # the input's sound, so the captions can be followed
            done = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", args.dirty,
                                   "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest",
                                   args.output])
            if done.returncode == 0:
                silent.unlink()
            else:
                silent.rename(args.output)
        else:
            silent.rename(args.output)
        print(f"before/after -> {args.output}")
    if args.zoom:
        if args.rows:
            y0, y1 = (int(v) for v in args.rows.split("-"))
        else:
            touched = np.flatnonzero(np.asarray(conf[::5]).any(axis=(0, 2)))
            y0, y1 = (int(touched.min()) - 10, int(touched.max()) + 11) if len(touched) else (0, conf.shape[1])
            y0, y1 = max(y0, 0), min(y1, conf.shape[1])
        if args.frames:
            frames = [int(v) for v in args.frames.split(",")]
        else:
            with_mask = np.flatnonzero(np.asarray(conf).reshape(len(conf), -1).any(1))
            pool = with_mask if len(with_mask) else np.arange(len(conf))
            frames = [int(pool[i]) for i in np.linspace(0, len(pool) - 1, 9).astype(int)]
        Path(args.zoom).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.zoom, band_still(args.dirty, args.cleaned, conf, (y0, y1), frames))
        print(f"caption strip, rows {y0}-{y1}, frames {frames} -> {args.zoom}")


if __name__ == "__main__":
    main()
