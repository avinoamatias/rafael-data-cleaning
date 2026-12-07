"""Aligning frames to each other (camera motion) with a homography.

A homography maps pixel coordinates of one frame onto another. It models camera
rotation/zoom/tilt exactly, and translation well when the scene is far or flat
(aerial footage, distant backgrounds). Strong parallax (near objects moving
differently from the background) breaks it; restore.py checks every warped
neighbour against the target before trusting it.

Overlay pixels (screen-fixed) are excluded from the estimation, otherwise they
would vote for "no motion".

Speed: only consecutive frames (t -> t+1) are estimated, once each and in
parallel. Any other pair is the product of the steps between them, so asking
for frame 3 -> frame 40 costs a matrix multiplication. Estimation runs on
downscaled frames (ORB at `work_side`, flow and scoring at 320/240 px, ECC at
`ecc_side`) and the result is scaled back to full resolution.
"""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FrameFeatures:
    keypoints: np.ndarray  # (N, 2) float32 pixel coordinates, at full resolution
    descriptors: np.ndarray | None  # (N, 32) uint8 ORB descriptors


class Aligner:
    """Camera motion between any two frames of a clip.

    `homography(src, dst)` maps pixel coordinates of frame src onto frame dst. The
    first call estimates all consecutive steps; frames separated by a failed step
    (scene cut, blank frame) are in different segments and get None.
    `steps` may give steps already known (t -> {t -> t+1 matrix or None}), e.g. those of
    the frames a chunk shares with the previous one (stream.py); they are not re-estimated.
    """

    def __init__(self, frames: np.ndarray, masks: np.ndarray | None = None,
                 n_features: int = 3000, ransac_px: float = 3.0, min_inliers: int = 15,
                 work_side: int = 960, ecc_side: int = 480, ecc_fine_side: int = 960, min_correlation: float = 0.5,
                 workers: int | None = None, steps: dict[int, np.ndarray | None] | None = None):
        self.frames = frames
        self.masks = masks
        self.n_features = n_features
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers
        self.work_side = work_side
        self.ecc_side = ecc_side
        self.ecc_fine_side = ecc_fine_side
        self.min_correlation = min_correlation
        self.workers = workers or os.cpu_count() or 1
        self._features: dict[int, FrameFeatures] = {}
        self._known = dict(steps or {})
        self._steps: list[np.ndarray | None] | None = None  # [t]: frame t -> frame t+1
        self._to_frame: list[np.ndarray] = []  # [t]: segment's first frame -> frame t
        self._from_frame: list[np.ndarray] = []  # inverses of _to_frame
        self._segment = np.zeros(len(frames), np.int32)
        self.seconds = 0.0  # time spent estimating

    # ---- public -----------------------------------------------------------------

    def prepare(self) -> None:
        """Estimate every consecutive step (called automatically by homography())."""
        if self._steps is not None:
            return
        start = time.perf_counter()
        t_count = len(self.frames)
        todo = [t for t in range(t_count - 1) if t not in self._known]
        with ThreadPoolExecutor(self.workers) as pool:  # OpenCV releases the GIL
            list(pool.map(self.features, sorted(set(todo) | {t + 1 for t in todo})))
            found = dict(zip(todo, pool.map(self._estimate_step, todo)))
        steps = [self._known[t] if t in self._known else found[t] for t in range(t_count - 1)]
        segment, acc = 0, np.eye(3)
        to_frame = [acc]
        for t, step in enumerate(steps):
            if step is None:
                segment, acc = segment + 1, np.eye(3)
            else:
                acc = step @ acc
                acc = acc / acc[2, 2]
            to_frame.append(acc)
            self._segment[t + 1] = segment
        self._steps = steps
        self._to_frame = to_frame
        self._from_frame = [np.linalg.inv(a) for a in to_frame]
        self.seconds = time.perf_counter() - start

    def homography(self, src: int, dst: int) -> np.ndarray | None:
        """3x3 matrix mapping pixel coords of frame `src` onto frame `dst`, or None if unreliable."""
        if src == dst:
            return np.eye(3)
        self.prepare()
        if self._segment[src] != self._segment[dst]:
            return None
        h = self._to_frame[dst] @ self._from_frame[src]
        return h / h[2, 2]

    @property
    def steps(self) -> list[np.ndarray | None]:
        """[t]: the matrix of frame t -> t+1, None where it failed."""
        self.prepare()
        return list(self._steps)

    def failed_steps(self) -> list[int]:
        """Frames t whose step t -> t+1 could not be estimated (segment boundaries)."""
        self.prepare()
        return [t for t, s in enumerate(self._steps) if s is None]

    def features(self, t: int) -> FrameFeatures:
        if t not in self._features:
            gray, usable, scale = self._resized(t, self.work_side)
            orb = cv2.ORB_create(self.n_features)  # one per call: thread-safe
            kps, desc = orb.detectAndCompute(gray.astype(np.uint8), usable)
            pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2) / scale
            self._features[t] = FrameFeatures(pts, desc)
        return self._features[t]

    # ---- one step ---------------------------------------------------------------

    def _estimate_step(self, t: int) -> np.ndarray | None:
        """Frame t -> t+1: best of ORB matching and dense flow, refined with ECC."""
        candidates = [self._estimate_orb(t, t + 1), self._estimate_flow(t, t + 1)]
        candidates = [c for c in candidates if c is not None and _plausible(c)]
        if not candidates:
            return None
        # keep the estimate under which src, warped, looks most like dst
        errors = [self._photometric_error(t, t + 1, c) for c in candidates]
        if not np.isfinite(min(errors)):
            return None
        h = self._refine_ecc(t, t + 1, candidates[int(np.argmin(errors))])
        # a scene cut still yields "some" homography: demand that the frames actually agree
        if self._correlation(t, t + 1, h) < self.min_correlation:
            return None
        return h

    def _resized(self, t: int, max_side: int) -> tuple[np.ndarray, np.ndarray, float]:
        """(gray float32, usable uint8 mask, scale) of frame t, downscaled to max_side."""
        hgt, wid = self.frames.shape[1:3]
        scale = min(1.0, max_side / max(hgt, wid))
        gray = cv2.cvtColor(self.frames[t], cv2.COLOR_BGR2GRAY)
        usable = self._usable(t)
        if scale < 1.0:
            size = (max(round(wid * scale), 8), max(round(hgt * scale), 8))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            usable = cv2.resize(usable, size, interpolation=cv2.INTER_NEAREST)
        return gray.astype(np.float32), usable, scale

    def _usable(self, t: int) -> np.ndarray:
        """uint8 map, 255 where frame t is not overlay (for OpenCV mask arguments)."""
        if self.masks is None:
            return np.full(self.frames.shape[1:3], 255, np.uint8)
        grown = cv2.dilate(self.masks[t].astype(np.uint8), np.ones((9, 9), np.uint8))
        return np.where(grown > 0, 0, 255).astype(np.uint8)

    def _photometric_error(self, src: int, dst: int, h: np.ndarray, max_side: int = 240) -> float:
        g_src, use_src, scale = self._resized(src, max_side)
        g_dst, use_dst, _ = self._resized(dst, max_side)
        hs = _scaled(h, scale)
        size = (g_dst.shape[1], g_dst.shape[0])
        warped = cv2.warpPerspective(g_src, hs, size, flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(use_src, hs, size, flags=cv2.INTER_NEAREST) > 0
        valid &= use_dst > 0
        if valid.sum() < 0.2 * valid.size:
            return np.inf  # too little overlap to judge
        return float(np.median(np.abs(warped - g_dst)[valid]))

    def _correlation(self, src: int, dst: int, h: np.ndarray, max_side: int = 240) -> float:
        """Normalised cross-correlation of frame dst and frame src warped onto it (1 = identical, ~0 = unrelated)."""
        g_src, use_src, scale = self._resized(src, max_side)
        g_dst, use_dst, _ = self._resized(dst, max_side)
        hs = _scaled(h, scale)
        size = (g_dst.shape[1], g_dst.shape[0])
        warped = cv2.warpPerspective(g_src, hs, size, flags=cv2.INTER_LINEAR)
        valid = (cv2.warpPerspective(use_src, hs, size, flags=cv2.INTER_NEAREST) > 0) & (use_dst > 0)
        if valid.sum() < 0.2 * valid.size:
            return 0.0
        a, b = warped[valid] - warped[valid].mean(), g_dst[valid] - g_dst[valid].mean()
        denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
        return float((a * b).sum() / denom) if denom > 0 else 0.0

    def _estimate_flow(self, src: int, dst: int, max_side: int = 320, grid: int = 4) -> np.ndarray | None:
        """Dense optical flow, for frames with too little texture for ORB."""
        g_src, usable, scale = self._resized(src, max_side)
        g_dst, _, _ = self._resized(dst, max_side)
        flow = cv2.calcOpticalFlowFarneback(g_src.astype(np.uint8), g_dst.astype(np.uint8), None,
                                            0.5, 4, 15, 5, 7, 1.5, 0)
        hgt, wid = g_src.shape
        ys, xs = np.mgrid[grid // 2:hgt:grid, grid // 2:wid:grid]
        keep = usable[ys, xs] > 0
        ys, xs = ys[keep], xs[keep]
        if len(xs) < self.min_inliers:
            return None
        p_src = np.stack([xs, ys], -1).astype(np.float32)
        p_dst = p_src + flow[ys, xs]
        h, inliers = cv2.findHomography(p_src, p_dst, cv2.RANSAC, self.ransac_px * scale)
        if h is None or inliers is None or inliers.mean() < 0.5:
            return None
        return _scaled(h, 1 / scale)

    def _refine_ecc(self, src: int, dst: int, h: np.ndarray, passes: int = 2,
                    outlier_k: float = 2.5, outlier_floor: float = 6.0, misalign_px: float = 1.0) -> np.ndarray:
        """Sub-pixel refinement by maximising image correlation (cv2.findTransformECC).

        Plain ECC fits every pixel, so moving objects (people, cars) pull it off: on
        real footage it made a correct estimate worse (0.02 px -> 1.3 px). Each pass
        therefore first drops pixels that disagree under the current estimate by more than
        a misalignment of `misalign_px` would explain.

        Coarse to fine: the last pass runs at full resolution divided by a whole number,
        at most `ecc_fine_side` (1080p -> 960, 720p -> 640): a fractional scale made ECC
        converge slowly (720p at 960: 4x the time of 640).
        ECC at 480 px is biased by ~0.02 px of its own resolution per step - 0.09 px at
        1080p (3.00 px estimated as 2.92) - and steps are composed: 30 frames apart that
        was 2.7 px, enough to reject every far neighbour when copying (now 0.1 px).
        """
        hgt, wid = self.frames.shape[1:3]
        fine = max(self.ecc_side, max(hgt, wid) // math.ceil(max(hgt, wid) / self.ecc_fine_side))
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
        refined = h
        for p in range(passes):
            side = fine if p == passes - 1 else self.ecc_side
            g_src, _, scale = self._resized(src, side)
            g_dst, usable, _ = self._resized(dst, side)
            size = (g_dst.shape[1], g_dst.shape[0])
            hs = _scaled(refined, scale)
            warped = cv2.warpPerspective(g_src, hs, size, flags=cv2.INTER_LINEAR)
            inside = cv2.warpPerspective(np.ones_like(usable), hs, size, flags=cv2.INTER_NEAREST) > 0
            if not inside.any():
                return h
            residual = cv2.GaussianBlur(np.abs(warped - g_dst), (5, 5), 0)
            limit = max(outlier_k * float(np.median(residual[inside])), outlier_floor)
            # a misalignment of d px leaves about |gradient| * d on every edge: that is what ECC is
            # about to correct, not a moving object. Dropping those edges took away the signal ECC
            # needs and biased slow steps towards no motion (0.5 px per step, 2-4 px over 30 frames)
            limit = limit + _gradient(g_dst) * misalign_px
            moving = cv2.dilate((residual > limit).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            keep = np.where((usable > 0) & ~moving, 255, 0).astype(np.uint8)
            # OpenCV documents this mask as marking valid pixels of the *input* (src) image, while
            # it is built in template (dst) coordinates: also move it into src coordinates and
            # keep only pixels valid in both, so moving objects are excluded either way
            keep_src = cv2.warpPerspective(keep, hs, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            template_mask = cv2.bitwise_and(keep, keep_src)
            # ECC warp maps template (dst) coords -> input (src) coords
            warp = _scaled(np.linalg.inv(refined), scale).astype(np.float32)
            try:
                _, warp = cv2.findTransformECC(g_dst, g_src, warp, cv2.MOTION_HOMOGRAPHY, criteria,
                                               template_mask, 3)
            except cv2.error:
                break  # did not converge: keep the last good estimate
            refined = _scaled(np.linalg.inv(warp.astype(np.float64)), 1 / scale)
        # reject refinements that jump far away from the initial estimate
        corners = np.array([[0, 0], [wid, 0], [0, hgt], [wid, hgt]], np.float32).reshape(-1, 1, 2)
        jump = np.linalg.norm(cv2.perspectiveTransform(corners, refined) - cv2.perspectiveTransform(corners, h),
                              axis=-1).max()
        return refined if jump < 0.05 * max(hgt, wid) else h

    def _estimate_orb(self, src: int, dst: int) -> np.ndarray | None:
        a, b = self.features(src), self.features(dst)
        if a.descriptors is None or b.descriptors is None:
            return None
        if len(a.descriptors) < self.min_inliers or len(b.descriptors) < self.min_inliers:
            return None
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(a.descriptors, b.descriptors)
        if len(matches) < self.min_inliers:
            return None
        p_src = a.keypoints[[m.queryIdx for m in matches]]
        p_dst = b.keypoints[[m.trainIdx for m in matches]]
        h, inliers = cv2.findHomography(p_src, p_dst, cv2.RANSAC, self.ransac_px)
        if h is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            return None
        return h


def _gradient(gray: np.ndarray) -> np.ndarray:
    """Smoothed gradient magnitude, in grey levels per pixel."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8
    return cv2.GaussianBlur(cv2.magnitude(gx, gy), (5, 5), 0)


def _scaled(h: np.ndarray, scale: float) -> np.ndarray:
    """The same homography expressed for images resized by `scale`."""
    s = np.diag([scale, scale, 1.0])
    return s @ h @ np.diag([1 / scale, 1 / scale, 1.0])


def _plausible(h: np.ndarray, max_scale: float = 2.0, max_perspective: float = 2e-3) -> bool:
    """Reject degenerate estimates: huge zoom, mirror flips, extreme perspective."""
    if not np.isfinite(h).all() or abs(h[2, 2]) < 1e-9:
        return False
    h = h / h[2, 2]
    det = np.linalg.det(h[:2, :2])
    return (1 / max_scale ** 2 < det < max_scale ** 2
            and abs(h[2, 0]) < max_perspective and abs(h[2, 1]) < max_perspective)


def warp_to(image: np.ndarray, h: np.ndarray, out_shape: tuple[int, int],
            offset: tuple[int, int] = (0, 0), nearest: bool = False) -> np.ndarray:
    """Warp `image` with homography `h` into a crop of the target frame.

    `out_shape` = (height, width) of the crop and `offset` = (x0, y0) its top-left
    corner in target-frame coordinates; warping only the crop keeps it fast.
    """
    x0, y0 = offset
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpPerspective(image, shift @ h, (out_shape[1], out_shape[0]), flags=flags,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def motion_magnitude(h: np.ndarray | None, size: tuple[int, int]) -> float:
    """Mean displacement in pixels of the frame corners under `h` (0 = no camera motion)."""
    if h is None:
        return 0.0
    hgt, wid = size
    corners = np.array([[0, 0], [wid, 0], [0, hgt], [wid, hgt]], np.float32).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, h)
    return float(np.linalg.norm((moved - corners).reshape(-1, 2), axis=1).mean())
