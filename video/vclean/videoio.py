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


class FrameReader:
    """Frames of a video file, or of a folder of images, one at a time (memory stays flat).

    Attributes: fps, size (H, W), count_hint (frame count from the file's metadata,
    None if unknown), count_exact (count_hint is certain: a folder of frames).
    Use as a context manager, or call close().
    """

    def __init__(self, path: str | Path, max_frames: int | None = None):
        path = Path(path)
        self.max_frames = max_frames
        self.count = 0  # frames returned so far
        self._cap = None
        self._files: list[Path] | None = None
        if path.is_dir():
            self._files = _image_files(path)
            if not self._files:
                raise IOError(f"no image frames found in {path}")
            self.fps, self.count_hint = 25.0, len(self._files)
        else:
            self._cap = cv2.VideoCapture(str(path))
            if not self._cap.isOpened():
                raise IOError(f"cannot open video: {path}")
            self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
            self.count_hint = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self.count_exact = self._files is not None
        if max_frames is not None and self.count_hint is not None:
            self.count_hint = min(self.count_hint, max_frames)
        self._next = self._read_raw()
        if self._next is None:
            raise IOError(f"no frames could be read from {path}")
        self.size = self._next.shape[:2]

    def read(self) -> np.ndarray | None:
        """The next frame (H, W, 3) BGR uint8, or None at the end."""
        frame, self._next = self._next, None
        if frame is None and (self.max_frames is None or self.count < self.max_frames):
            frame = self._read_raw()
        if frame is not None and (self.max_frames is None or self.count < self.max_frames):
            self.count += 1
            return frame
        return None

    def _read_raw(self) -> np.ndarray | None:
        if self._files is not None:
            if self.count >= len(self._files):
                return None
            frame = cv2.imread(str(self._files[self.count]), cv2.IMREAD_COLOR)
            if frame is None:
                raise IOError(f"cannot read {self._files[self.count]}")
            return frame
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_video(path: str | Path, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Read a video file, or a folder of image frames, into (frames, fps)."""
    with FrameReader(path, max_frames) as reader:
        frames = []
        while (frame := reader.read()) is not None:
            frames.append(frame)
        return np.stack(frames), reader.fps


class VideoWriter:
    """Write frames batch by batch: a video file, or a folder of PNGs if `path` has no
    video extension. Single-channel input (masks, confidence maps) is written as grey.
    Uses ffmpeg/H.264 when available (plays everywhere); falls back to OpenCV mp4v.
    Use as a context manager, or call close() (which reports ffmpeg errors).
    """

    def __init__(self, path: str | Path, fps: float, lossless: bool = False):
        self.path, self.fps, self.lossless = Path(path), fps, lossless
        self.count = 0
        self._proc: subprocess.Popen | None = None
        self._cv: cv2.VideoWriter | None = None
        self._folder = self.path.suffix.lower() not in VIDEO_EXTS
        if self._folder:
            self.path.mkdir(parents=True, exist_ok=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, frames: np.ndarray) -> None:
        """Append frames (N, H, W, 3) BGR uint8, or (N, H, W) grey / bool."""
        frames = _to_bgr(frames)
        if self._folder:
            for frame in frames:
                cv2.imwrite(str(self.path / f"frame_{self.count:05d}.png"), frame)
                self.count += 1
            return
        if self._proc is None and self._cv is None:
            self._open(*frames.shape[1:3])
        if self._proc is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frames).tobytes())
            except BrokenPipeError:
                self.close()  # raises with ffmpeg's message
                raise
        else:
            for frame in frames:
                self._cv.write(frame)
        self.count += len(frames)

    def _open(self, h: int, w: int) -> None:
        if not shutil.which("ffmpeg"):
            if self.lossless:  # OpenCV's writer is lossy: the output would differ outside the mask too
                raise RuntimeError("lossless output needs ffmpeg on the PATH (apt install ffmpeg)")
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            return
        if self.lossless:
            # RGB H.264, crf 0: bit-exact (a YUV detour would round every pixel by 1-2 levels)
            codec = ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "bgr24"]
        else:
            # yuv420p needs even width/height; keep the exact size with 4:4:4 when it is odd
            chroma = "yuv420p" if w % 2 == 0 and h % 2 == 0 else "yuv444p"
            codec = ["-c:v", "libx264", "-crf", "17", "-pix_fmt", chroma]
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{self.fps}", "-i", "-",
               *codec, str(self.path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE)

    def close(self) -> None:
        if self._cv is not None:
            self._cv.release()
            self._cv = None
        if self._proc is not None:
            proc, self._proc = self._proc, None
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            err = proc.stderr.read()
            if proc.wait() != 0:
                raise IOError(f"ffmpeg failed: {err.decode(errors='replace')}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type is not None and self._proc is not None:
            self._proc.kill()  # failed mid-way: do not wait for a half-written file
            self._proc.wait()
            self._proc = None
        self.close()


def write_video(path: str | Path, frames: np.ndarray, fps: float, lossless: bool = False) -> None:
    """Write frames to a video file, or to a folder of PNGs if `path` has no video extension."""
    with VideoWriter(path, fps, lossless) as writer:
        writer.write(frames)


MASK_THRESHOLD = 10  # of 255: soft / semi-transparent masks count; lossy-video noise does not


class MaskReader:
    """Masks one frame at a time. `path` may be:
      - a folder of per-frame mask images (sorted by name), or one image in the folder,
      - a single mask image, used for every frame (static overlay),
      - a mask video.
    Any pixel brighter than MASK_THRESHOLD counts as overlay, so soft masks (alpha of a
    semi-transparent watermark) are kept whole. Masks are resized (nearest) to `size` (H, W).
    Attributes: static (one mask for every frame), count (number of masks; None for a video).
    """

    def __init__(self, path: str | Path, size: tuple[int, int]):
        self.path, self.size = Path(path), size
        self.read_count = 0
        self._cap = None
        self._files: list[Path] = []
        self._static: np.ndarray | None = None
        if self.path.is_dir():
            self._files = _image_files(self.path)
            if not self._files:
                raise IOError(f"no mask images found in {self.path}")
        elif self.path.suffix.lower() in IMAGE_EXTS:
            self._files = [self.path]
        elif self.path.suffix.lower() in VIDEO_EXTS:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise IOError(f"cannot open mask video: {self.path}")
        else:
            raise IOError(f"unsupported mask path: {self.path}")
        if len(self._files) == 1:
            self._static = self._load(self._files[0])
        self.static = self._static is not None
        self.count = None if self._cap is not None else (None if self.static else len(self._files))

    def read(self) -> np.ndarray | None:
        """The next mask (H, W) bool, or None when there are no more."""
        if self._static is not None:
            m = self._static
        elif self._cap is not None:
            ok, frame = self._cap.read()
            m = self._binarise(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) if ok else None
        else:
            m = self._load(self._files[self.read_count]) if self.read_count < len(self._files) else None
        if m is not None:
            self.read_count += 1
        return m

    def remaining(self) -> int:
        """How many masks are left (reads a mask video to its end)."""
        if self.static:
            return 0
        if self._cap is None:
            return len(self._files) - self.read_count
        n = 0
        while self._cap.grab():
            n += 1
        return n

    def _load(self, file: Path) -> np.ndarray:
        m = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise IOError(f"could not read mask image {file}")
        return self._binarise(m)

    def _binarise(self, m: np.ndarray) -> np.ndarray:
        h, w = self.size
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m > MASK_THRESHOLD

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_masks(path: str | Path, n_frames: int, size: tuple[int, int], allow_extra: bool = False) -> np.ndarray:
    """Read masks for a video with `n_frames` frames of (H, W) = `size` (see MaskReader).
    allow_extra: more masks than frames is fine (video read with max_frames); the first are used.
    """
    with MaskReader(path, size) as reader:
        masks = []
        while len(masks) < n_frames and (m := reader.read()) is not None:
            masks.append(m)
        extra = 0 if allow_extra else reader.remaining()
    if len(masks) != n_frames or extra:
        raise ValueError(f"{len(masks) + extra} masks for {n_frames} frames in {path}")
    return np.stack(masks)


def write_masks(folder: str | Path, masks: np.ndarray, first: int = 0) -> None:
    """Write bool masks as frame_00000.png ... (white = overlay); numbering starts at `first`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(masks, first):
        cv2.imwrite(str(folder / f"frame_{i:05d}.png"), m.astype(np.uint8) * 255)


class NpyWriter:
    """Append (N, H, W) uint8 blocks to a .npy file whose length is known only at the end."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp = self.path.with_name(self.path.name + ".part")
        self._file = open(self._tmp, "wb")
        self._frame_shape: tuple[int, ...] | None = None
        self.count = 0

    def write(self, block: np.ndarray) -> None:
        self._frame_shape = block.shape[1:]
        self._file.write(np.ascontiguousarray(block, np.uint8).tobytes())
        self.count += len(block)

    def close(self) -> None:
        if self._file.closed:
            return
        self._file.close()
        if self._frame_shape is None:
            self._tmp.unlink()
            return
        shape = (self.count, *self._frame_shape)
        src = np.memmap(self._tmp, np.uint8, "r", shape=shape)
        dst = np.lib.format.open_memmap(self.path, "w+", np.uint8, shape)
        for i in range(0, self.count, 64):
            dst[i:i + 64] = src[i:i + 64]
        dst.flush()
        del src, dst
        self._tmp.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _image_files(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)


def _to_bgr(frames: np.ndarray) -> np.ndarray:
    if frames.dtype == bool:
        frames = frames.astype(np.uint8) * 255
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=-1)
    return frames.astype(np.uint8, copy=False)
