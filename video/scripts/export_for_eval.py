"""Export sampled video frames in the folder layout of the dirtying team's image evaluator.

Their `evaluate.py` (repo aviadhadad1234-hash/dirty-images) scores single images. This script
does not score anything: it only writes frames where that tool looks for them, one tree per
camera type so static and moving get separate tables:

    <out>/<camera>/dataset/<category>/{dirty,clean,mask}/<camera>_<frame>.png
    <out>/<camera>/<name>/masks/<category>/<camera>_<frame>.png     (from --masks)
    <out>/<camera>/<name>/cleaned/<category>/<camera>_<frame>.png   (from --cleaned)

Inputs follow the naming of the runs in video/STATUS.md:
    --videos  folder with <category>/<camera>/{dirty.mp4, clean.mp4, mask.png}
    --cleaned NAME=DIR   DIR/<category>_<camera>.mp4          (output of clean.py)
    --masks   NAME=DIR   DIR/<category>_<camera>_masks/frame_00000.png ...   (clean.py --save-mask)

    python video/scripts/export_for_eval.py --videos ../dirty-images/videos --every 10 \\
        --masks auto=outputs/auto --cleaned auto=outputs/auto --cleaned gt_mask=outputs/gt --out outputs/eval
    cd ../dirty-images && python evaluate.py --dataset ../rafael-data-cleaning/outputs/eval/moving/dataset \\
        --method name=auto,masks=../rafael-data-cleaning/outputs/eval/moving/auto/masks,cleaned=... --baselines
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

CATEGORIES = ("text", "big", "watermark")
CAMERAS = ("static", "moving")


def read_frames(path: Path, keep: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot read {path}")
    out, t = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if t in keep:
            out[t] = frame
        t += 1
    cap.release()
    return out


def frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def name_dir(spec: str) -> tuple[str, Path]:
    name, sep, folder = spec.partition("=")
    if not sep or not name or not folder:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {spec!r}")
    return name, Path(folder)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--every", type=int, default=10, help="export every N-th frame (default 10)")
    p.add_argument("--masks", type=name_dir, action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--cleaned", type=name_dir, action="append", default=[], metavar="NAME=DIR")
    args = p.parse_args(argv)

    for camera in CAMERAS:
        for category in CATEGORIES:
            src = args.videos / category / camera
            if not (src / "dirty.mp4").exists():
                continue
            keep = set(range(0, frame_count(src / "dirty.mp4"), max(args.every, 1)))
            root = args.out / camera
            ds = root / "dataset" / category
            for sub in ("dirty", "clean", "mask"):
                (ds / sub).mkdir(parents=True, exist_ok=True)
            ids = {t: f"{camera}_{t:05d}" for t in keep}
            for kind in ("dirty", "clean"):
                for t, frame in read_frames(src / f"{kind}.mp4", keep).items():
                    cv2.imwrite(str(ds / kind / f"{ids[t]}.png"), frame)
            for t in keep:  # one mask for every frame: copied as is, the evaluator thresholds it
                shutil.copyfile(src / "mask.png", ds / "mask" / f"{ids[t]}.png")

            stem = f"{category}_{camera}"
            for name, folder in args.masks:
                dst = root / name / "masks" / category
                dst.mkdir(parents=True, exist_ok=True)
                for t in keep:
                    m = folder / f"{stem}_masks" / f"frame_{t:05d}.png"
                    if m.exists():
                        shutil.copyfile(m, dst / f"{ids[t]}.png")
                    else:
                        print(f"missing mask {m}")
            for name, folder in args.cleaned:
                dst = root / name / "cleaned" / category
                dst.mkdir(parents=True, exist_ok=True)
                if not (folder / f"{stem}.mp4").exists():
                    print(f"missing cleaned video {folder / f'{stem}.mp4'}")
                    continue
                frames = read_frames(folder / f"{stem}.mp4", keep)
                if len(frames) != len(keep):
                    print(f"{folder / f'{stem}.mp4'}: {len(frames)} of {len(keep)} frames")
                for t, frame in frames.items():
                    cv2.imwrite(str(dst / f"{ids[t]}.png"), frame)
            print(f"{camera}/{category}: {len(keep)} frames")


if __name__ == "__main__":
    main()
