"""Processing a long video in chunks, so memory does not grow with its length.

restore() and the detectors want the frames of a clip in memory. A 30 s 1080p clip
is 900 frames, 5.6 GB as raw pixels, and processing needs about three times that.
So the video is cut into chunks that fit a memory budget, each with `context`
extra frames on both sides:

    video     |0 ............................................................ T|
    chunk 1   [ core 1 ............... | context ]
    chunk 2                  [ context | core 2 ............... | context ]
    chunk 3                                             [ context | core 3 ... ]

Each chunk is processed as if it were the whole clip; only its core is written.
With context = the temporal window, every core frame sees all the neighbours it
would have seen in one pass, so copying from other frames gives the same result.
Fitted quantities (overlay opacity, a detected static mask) come from each chunk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .videoio import FrameReader, MaskReader


class MaskCountError(ValueError):
    """The masks end before the video does."""


BYTES_PER_PIXEL = 14  # measured peak of the cascade per frame pixel, buffers and outputs included


@dataclass
class Chunk:
    first: int                # index of frames[0] in the whole video
    frames: np.ndarray        # (N, H, W, 3) view into the reading buffer: valid until the next chunk
    masks: np.ndarray | None  # (N, H, W) bool, if masks are read alongside
    keep: slice               # the core: frames[keep] are written for this chunk

    @property
    def core_range(self) -> tuple[int, int]:
        """(first, stop) of the core in whole-video frame numbers."""
        return self.first + self.keep.start, self.first + self.keep.stop


def frames_that_fit(size: tuple[int, int], memory_gb: float) -> int:
    """How many frames of (H, W) one chunk may hold within `memory_gb`."""
    h, w = size
    return max(int(memory_gb * 1e9 / (BYTES_PER_PIXEL * h * w)), 1)


def iter_chunks(frames: FrameReader, capacity: int, context: int,
                masks: MaskReader | None = None) -> Iterator[Chunk]:
    """Chunks of at most `capacity` frames (context included) covering the whole video.

    Every frame is in exactly one core. A chunk's core is preceded and followed by up to
    `context` frames (fewer only at the ends of the video). capacity must exceed 2 * context.
    Raises MaskCountError if `masks` runs out before the frames do.
    """
    if capacity <= 2 * context:
        raise ValueError(f"a chunk of {capacity} frames leaves no core with {context} context frames per side")
    h, w = frames.size
    buf = np.empty((capacity, h, w, 3), np.uint8)
    mbuf = np.empty((capacity, h, w), bool) if masks is not None else None
    first, n, done = 0, 0, 0  # buf holds frames first .. first+n-1; frames before `done` are written
    while True:
        end = False
        while n < capacity:
            frame = frames.read()
            if frame is None:
                end = True
                break
            buf[n] = frame
            if masks is not None:
                m = masks.read()
                if m is None:
                    raise MaskCountError(f"the masks end after {masks.read_count} frames, the video goes on")
                mbuf[n] = m
            n += 1
        stop = first + n if end else first + n - context
        yield Chunk(first, buf[:n], mbuf[:n] if mbuf is not None else None,
                    slice(done - first, stop - first))
        if end:
            return
        # keep the last frames: the next core starts at `stop`, with `context` frames before it
        shift = stop - context - first
        buf[:n - shift] = buf[shift:n]
        if mbuf is not None:
            mbuf[:n - shift] = mbuf[shift:n]
        first, n, done = first + shift, n - shift, stop
