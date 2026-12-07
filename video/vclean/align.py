"""Aligning frames to each other (camera motion) with a homography.

A homography maps pixel coordinates of one frame onto another. It models camera
rotation/zoom/tilt exactly, and translation well when the scene is far or flat
(aerial footage, distant backgrounds). Strong parallax (near objects moving
differently from the background) breaks it; restore.py checks every warped
neighbour against the target before trusting it.

Overlay pixels (screen-fixed) are excluded from feature detection, otherwise
their keypoints would vote for "no motion".
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FrameFeatures:
    keypoints: np.ndarray  # (N, 2) float32 pixel coordinates
    descriptors: np.ndarray | None  # (N, 32) uint8 ORB descriptors


class Aligner:
    """Computes features once per frame, homographies on demand (cached)."""

    def __init__(self, frames: np.ndarray, masks: np.ndarray | None = None,
                 n_features: int = 3000, ransac_px: float = 3.0, min_inliers: int = 15):
        self.frames = frames
        self.masks = masks
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers
        self._orb = cv2.ORB_create(n_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._features: dict[int, FrameFeatures] = {}
        self._homographies: dict[tuple[int, int], np.ndarray | None] = {}

    def features(self, t: int) -> FrameFeatures:
        if t not in self._features:
            gray = cv2.cvtColor(self.frames[t], cv2.COLOR_BGR2GRAY)
            detect_mask = None
            if self.masks is not None:
                # ORB mask: non-zero = may detect. Grow the overlay a bit so its edges are excluded too.
                grown = cv2.dilate(self.masks[t].astype(np.uint8), np.ones((9, 9), np.uint8))
                detect_mask = np.where(grown > 0, 0, 255).astype(np.uint8)
            kps, desc = self._orb.detectAndCompute(gray, detect_mask)
            pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
            self._features[t] = FrameFeatures(pts, desc)
        return self._features[t]

    def homography(self, src: int, dst: int) -> np.ndarray | None:
        """3x3 matrix mapping pixel coords of frame `src` onto frame `dst`, or None if unreliable.

        Tries, in order: ORB feature matching, dense optical flow (low-texture frames),
        chaining consecutive frames (far-apart pairs). The result is refined to
        sub-pixel accuracy with ECC.
        """
        if src == dst:
            return np.eye(3)
        key = (src, dst)
        if key not in self._homographies:
            candidates = [self._estimate_orb(src, dst)]
            if abs(src - dst) <= 2:
                candidates.append(self._estimate_flow(src, dst))
            if abs(src - dst) > 1:
                candidates.append(self._chain(src, dst))
            candidates = [c for c in candidates if c is not None and _plausible(c)]
            h = None
            if candidates:
                # keep the estimate under which src, warped, looks most like dst
                h = min(candidates, key=lambda c: self._photometric_error(src, dst, c))
                h = self._refine_ecc(src, dst, h)
            self._homographies[key] = h
            self._homographies[(dst, src)] = None if h is None else np.linalg.inv(h)
        return self._homographies[key]

    def _small(self, t: int, max_side: int = 240) -> tuple[np.ndarray, np.ndarray, float]:
        hgt, wid = self.frames.shape[1:3]
        scale = min(1.0, max_side / max(hgt, wid))
        size = (max(int(wid * scale), 8), max(int(hgt * scale), 8))
        gray = cv2.resize(cv2.cvtColor(self.frames[t], cv2.COLOR_BGR2GRAY), size).astype(np.float32)
        usable = cv2.resize(self._usable(t), size, interpolation=cv2.INTER_NEAREST) > 0
        return gray, usable, scale

    def _photometric_error(self, src: int, dst: int, h: np.ndarray) -> float:
        g_src, use_src, scale = self._small(src)
        g_dst, use_dst, _ = self._small(dst)
        s = np.diag([scale, scale, 1.0])
        hs = s @ h @ np.linalg.inv(s)
        size = (g_dst.shape[1], g_dst.shape[0])
        warped = cv2.warpPerspective(g_src, hs, size, flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(use_src.astype(np.uint8), hs, size, flags=cv2.INTER_NEAREST) > 0
        valid &= use_dst
        if valid.sum() < 0.2 * valid.size:
            return np.inf  # too little overlap to judge
        return float(np.median(np.abs(warped - g_dst)[valid]))

    def _usable(self, t: int) -> np.ndarray:
        """uint8 map, 255 where frame t is not overlay (for OpenCV mask arguments)."""
        if self.masks is None:
            return np.full(self.frames.shape[1:3], 255, np.uint8)
        grown = cv2.dilate(self.masks[t].astype(np.uint8), np.ones((9, 9), np.uint8))
        return np.where(grown > 0, 0, 255).astype(np.uint8)

    def _chain(self, src: int, dst: int) -> np.ndarray | None:
        step = 1 if dst > src else -1
        h = np.eye(3)
        for t in range(src, dst, step):
            hop = self.homography(t, t + step)
            if hop is None:
                return None
            h = hop @ h
        return h

    def _estimate_flow(self, src: int, dst: int, grid: int = 8) -> np.ndarray | None:
        g_src = cv2.cvtColor(self.frames[src], cv2.COLOR_BGR2GRAY)
        g_dst = cv2.cvtColor(self.frames[dst], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(g_src, g_dst, None, 0.5, 4, 21, 5, 7, 1.5, 0)
        hgt, wid = g_src.shape
        ys, xs = np.mgrid[grid // 2:hgt:grid, grid // 2:wid:grid]
        keep = self._usable(src)[ys, xs] > 0
        ys, xs = ys[keep], xs[keep]
        if len(xs) < self.min_inliers:
            return None
        p_src = np.stack([xs, ys], -1).astype(np.float32)
        p_dst = p_src + flow[ys, xs]
        h, inliers = cv2.findHomography(p_src, p_dst, cv2.RANSAC, self.ransac_px)
        if h is None or inliers is None or inliers.mean() < 0.5:
            return None
        return h

    def _refine_ecc(self, src: int, dst: int, h: np.ndarray, max_side: int = 480) -> np.ndarray:
        """Sub-pixel refinement by maximising image correlation (cv2.findTransformECC)."""
        hgt, wid = self.frames.shape[1:3]
        scale = min(1.0, max_side / max(hgt, wid))
        size = (max(int(wid * scale), 8), max(int(hgt * scale), 8))
        g_src = cv2.resize(cv2.cvtColor(self.frames[src], cv2.COLOR_BGR2GRAY), size).astype(np.float32)
        g_dst = cv2.resize(cv2.cvtColor(self.frames[dst], cv2.COLOR_BGR2GRAY), size).astype(np.float32)
        usable = cv2.resize(self._usable(dst), size, interpolation=cv2.INTER_NEAREST)
        s = np.diag([scale, scale, 1.0])
        # ECC warp maps template (dst) coords -> input (src) coords
        warp = (s @ np.linalg.inv(h) @ np.linalg.inv(s)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
        try:
            _, warp = cv2.findTransformECC(g_dst, g_src, warp, cv2.MOTION_HOMOGRAPHY, criteria, usable, 3)
        except cv2.error:
            return h  # did not converge: keep the unrefined estimate
        refined = np.linalg.inv(s) @ np.linalg.inv(warp.astype(np.float64)) @ s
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
        matches = self._matcher.match(a.descriptors, b.descriptors)
        if len(matches) < self.min_inliers:
            return None
        p_src = a.keypoints[[m.queryIdx for m in matches]]
        p_dst = b.keypoints[[m.trainIdx for m in matches]]
        h, inliers = cv2.findHomography(p_src, p_dst, cv2.RANSAC, self.ransac_px)
        if h is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            return None
        return h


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
