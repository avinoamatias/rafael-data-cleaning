"""Video inpainting with ProPainter (Zhou et al., ICCV 2023), run as an external program.

ProPainter fills a hole from the whole clip: it computes optical flow (RAFT),
completes the flow inside the hole, propagates pixels along it, and synthesises
what is still missing with a transformer. In our cascade it is the last stage:
it gets only the pixels that copying from aligned frames could not fill, and
only those pixels are taken from its output.

Licence: ProPainter is under the NTU S-Lab License 1.0, non-commercial use only
(commercial use needs the authors' permission). Its code is therefore not part
of this repository: clone it next to it and point PROPAINTER_DIR at the clone.

Setup on the GPU machine:
    git clone https://github.com/sczhou/ProPainter
    pip install -r ProPainter/requirements.txt
    export PROPAINTER_DIR=$PWD/ProPainter
    export PROPAINTER_PYTHON=/path/to/python  # only if ProPainter has its own environment
Its weights (~200 MB) download into ProPainter/weights on the first run.

GPU memory (ProPainter README, fp32 / fp16, 80-frame sub-videos): 720x480
13 / 8 GB, 1280x720 OOM / 25 GB. The defaults below target a 16 GB card
(Tesla T4): fp16, frames above `max_pixels` processed downscaled, and long clips
in chunks, because ProPainter keeps the whole clip it is given on the GPU.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SETUP = ("ProPainter not found. Clone it and point PROPAINTER_DIR (or --propainter-dir) at the clone:\n"
         "  git clone https://github.com/sczhou/ProPainter\n"
         "  pip install -r ProPainter/requirements.txt\n"
         "  export PROPAINTER_DIR=$PWD/ProPainter")


# RAFT (ProPainter's flow) pools 1/8-resolution features 3 more times; a side under
# 128 px shrinks to a single row there and the flow comes out NaN (then it crashes).
MIN_SIDE = 128


class ProPainterNotFound(RuntimeError):
    pass


@dataclass
class ProPainterOptions:
    directory: str | None = None  # clone of github.com/sczhou/ProPainter (default: $PROPAINTER_DIR)
    python: str | None = None     # interpreter with ProPainter's requirements ($PROPAINTER_PYTHON or this one)
    fp16: bool = True             # half precision: half the memory, fast on T4 tensor cores
    max_pixels: int = 400_000     # larger frames are processed downscaled (~10 GB model peak, fp16)
    chunk: int = 100              # frames per ProPainter run (it keeps them all, plus flows, on the GPU)
    context: int = 10             # extra frames given on each side of a chunk, for propagation
    mask_dilation: int = 4        # ProPainter's own growth of the hole (it regenerates that ring)
    extra_args: tuple[str, ...] = ()  # passed through, e.g. ("--neighbor_length", "6")


def find_propainter(directory: str | None = None) -> Path:
    """The ProPainter clone to use, or ProPainterNotFound with setup instructions."""
    d = directory or os.environ.get("PROPAINTER_DIR")
    if not d:
        raise ProPainterNotFound(SETUP)
    path = Path(d).expanduser().resolve()
    if not (path / "inference_propainter.py").is_file():
        raise ProPainterNotFound(f"{path} has no inference_propainter.py.\n{SETUP}")
    return path


def propainter_fill(frames: np.ndarray, masks: np.ndarray, options: ProPainterOptions | None = None,
                    cuts: list[int] | None = None) -> np.ndarray:
    """Fill the masked pixels of `frames` (T,H,W,3 BGR uint8) with ProPainter.

    Pixels outside `masks` (T,H,W bool) are returned unchanged. `masks` may change from
    frame to frame (e.g. captions). cuts: shot cuts (step t: between frames t and t+1); every
    shot is run on its own, so ProPainter never propagates pixels from one shot into another.
    """
    options = options or ProPainterOptions()
    repo = find_propainter(options.directory)
    out = frames.copy()
    bounds = [0] + sorted(c + 1 for c in (cuts or []) if 0 <= c < len(frames) - 1) + [len(frames)]
    for first, end in zip(bounds, bounds[1:]):  # one shot (the whole clip without cuts)
        for start in range(first, end, options.chunk):
            stop = min(start + options.chunk, end)
            if not masks[start:stop].any():
                continue
            a, b = max(first, start - options.context), min(end, stop + options.context)
            result = _run(repo, frames[a:b], masks[a:b], options)
            hole = masks[start:stop]
            out[start:stop][hole] = result[start - a:stop - a][hole]
    return out


def process_size(width: int, height: int, max_pixels: int) -> tuple[int, int, bool]:
    """(width, height, downscaled?) to run ProPainter at; it needs multiples of 8.

    Small frames are padded up to a multiple of 8 and at least MIN_SIDE (no
    resampling), large ones are downscaled to fit `max_pixels`.
    """
    if width * height <= max_pixels:
        return (max(math.ceil(width / 8) * 8, MIN_SIDE), max(math.ceil(height / 8) * 8, MIN_SIDE), False)
    scale = math.sqrt(max_pixels / (width * height))
    return (max(int(width * scale) // 8 * 8, MIN_SIDE), max(int(height * scale) // 8 * 8, MIN_SIDE), True)


def to_process(frame: np.ndarray, mask: np.ndarray, size: tuple[int, int, bool]) -> tuple[np.ndarray, np.ndarray]:
    """Frame and mask (uint8, 255 = hole) at ProPainter's processing size."""
    pw, ph, scaled = size
    m = mask.astype(np.uint8) * 255
    if scaled:
        # INTER_AREA + any coverage: thin strokes must not vanish when shrinking the mask
        m = np.where(cv2.resize(m, (pw, ph), interpolation=cv2.INTER_AREA) > 0, 255, 0).astype(np.uint8)
        return cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA), m
    h, w = mask.shape
    pad = (0, ph - h, 0, pw - w)
    # the mask is mirrored too: an overlay touching the edge is mirrored into the padding,
    # and must stay marked there, or ProPainter would copy it back as known background
    return (cv2.copyMakeBorder(frame, *pad, cv2.BORDER_REFLECT_101),
            cv2.copyMakeBorder(m, *pad, cv2.BORDER_REFLECT_101))


def from_process(frame: np.ndarray, width: int, height: int, scaled: bool) -> np.ndarray:
    if scaled:
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
    return frame[:height, :width]


def _run(repo: Path, frames: np.ndarray, masks: np.ndarray, options: ProPainterOptions) -> np.ndarray:
    if len(frames) == 1:  # a one-frame shot: its flow needs a pair, so give it the frame twice
        return _run(repo, np.repeat(frames, 2, axis=0), np.repeat(masks, 2, axis=0), options)[:1]
    t_count, height, width = masks.shape
    size = process_size(width, height, options.max_pixels)
    with tempfile.TemporaryDirectory(prefix="propainter_") as tmp:
        clip_dir, mask_dir, out_dir = Path(tmp, "clip"), Path(tmp, "masks"), Path(tmp, "out")
        clip_dir.mkdir()
        mask_dir.mkdir()
        for i in range(t_count):
            f, m = to_process(frames[i], masks[i], size)
            cv2.imwrite(str(clip_dir / f"{i:05d}.png"), f)
            cv2.imwrite(str(mask_dir / f"{i:05d}.png"), m)
        python = options.python or os.environ.get("PROPAINTER_PYTHON") or sys.executable
        cmd = [python, "inference_propainter.py",
               "-i", str(clip_dir), "-m", str(mask_dir), "-o", str(out_dir), "--save_frames",
               "--mask_dilation", str(options.mask_dilation), *options.extra_args]
        if options.fp16:
            cmd.append("--fp16")  # ProPainter ignores it on CPU
        done = subprocess.run(cmd, cwd=repo)  # its progress output goes straight to the terminal
        if done.returncode != 0:
            raise RuntimeError(f"ProPainter failed with exit code {done.returncode} (its output is above)")
        files = sorted(Path(out_dir, "clip", "frames").glob("*.png"), key=lambda p: int(p.stem))
        if len(files) != t_count:
            raise RuntimeError(f"ProPainter returned {len(files)} frames for {t_count}")
        return np.stack([from_process(cv2.imread(str(p)), width, height, size[2]) for p in files])
