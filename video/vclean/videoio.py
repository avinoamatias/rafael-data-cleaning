"""Reading and writing videos, masks and confidence maps.

Conventions used across the package:
  frames      uint8 array, shape (T, H, W, 3), BGR (OpenCV order)
  masks       bool array,  shape (T, H, W); True = overlay pixel to remove
  confidence  uint8 array, shape (T, H, W); see restore.Confidence for the codes
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_video(path: str | Path, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Read a video file, or a folder of image frames, into (frames, fps)."""
    path = Path(path)
    if path.is_dir():
        files = _image_files(path)
        if max_frames is not None:
            files = files[:max_frames]
        if not files:
            raise IOError(f"no image frames found in {path}")
        return np.stack([cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files]), 25.0

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise IOError(f"no frames could be read from {path}")
    return np.stack(frames), float(fps)


def write_video(path: str | Path, frames: np.ndarray, fps: float, lossless: bool = False) -> None:
    """Write frames to a video file, or to a folder of PNGs if `path` has no video extension.

    Single-channel input (masks, confidence maps) is written as grey video.
    Uses ffmpeg/H.264 when available (plays everywhere); falls back to OpenCV mp4v.
    """
    path = Path(path)
    frames = _to_bgr(frames)
    if path.suffix.lower() not in VIDEO_EXTS:
        path.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames):
            cv2.imwrite(str(path / f"frame_{i:05d}.png"), frame)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    _, h, w = frames.shape[:3]
    if shutil.which("ffmpeg"):
        if lossless:
            # RGB H.264, crf 0: bit-exact (a YUV detour would round every pixel by 1-2 levels)
            codec = ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "bgr24"]
        else:
            # yuv420p needs even width/height; keep the exact size with 4:4:4 when it is odd
            chroma = "yuv420p" if w % 2 == 0 and h % 2 == 0 else "yuv444p"
            codec = ["-c:v", "libx264", "-crf", "17", "-pix_fmt", chroma]
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
               *codec, str(path)]
        proc = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
        if proc.returncode != 0:
            raise IOError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
        return

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()


MASK_THRESHOLD = 10  # of 255: soft / semi-transparent masks count; lossy-video noise does not


def read_masks(path: str | Path, n_frames: int, size: tuple[int, int], allow_extra: bool = False) -> np.ndarray:
    """Read masks for a video with `n_frames` frames of (H, W) = `size`.

    `path` may be:
      - a folder of per-frame mask images (sorted by name), or one image in the folder,
      - a single mask image, used for every frame (static overlay),
      - a mask video.
    Any pixel brighter than MASK_THRESHOLD counts as overlay, so soft masks (alpha of a
    semi-transparent watermark) are kept whole. Masks are resized (nearest) if needed.
    allow_extra: more masks than frames is fine (video read with max_frames); the first are used.
    """
    path = Path(path)
    if path.is_dir():
        files = _image_files(path)
        if not files:
            raise IOError(f"no mask images found in {path}")
        raw = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    elif path.suffix.lower() in IMAGE_EXTS:
        raw = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)]
    elif path.suffix.lower() in VIDEO_EXTS:
        vid, _ = read_video(path)
        raw = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in vid]
    else:
        raise IOError(f"unsupported mask path: {path}")

    h, w = size
    masks = []
    for m in raw:
        if m is None:
            raise IOError(f"could not read a mask image under {path}")
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        masks.append(m > MASK_THRESHOLD)
    masks = np.stack(masks)

    if len(masks) == 1:
        return np.repeat(masks, n_frames, axis=0)
    if allow_extra and len(masks) > n_frames:
        return masks[:n_frames]
    if len(masks) != n_frames:
        raise ValueError(f"{len(masks)} masks for {n_frames} frames in {path}")
    return masks


def write_masks(folder: str | Path, masks: np.ndarray) -> None:
    """Write bool masks as frame_00000.png ... (white = overlay)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(masks):
        cv2.imwrite(str(folder / f"frame_{i:05d}.png"), m.astype(np.uint8) * 255)


def _image_files(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)


def _to_bgr(frames: np.ndarray) -> np.ndarray:
    if frames.dtype == bool:
        frames = frames.astype(np.uint8) * 255
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=-1)
    return frames.astype(np.uint8, copy=False)
