"""The images team's trained U-Nets as our single-image detector (--detector). Their code, their weights.

  python clean.py talk.mp4 --captions detector --detector vclean.team_detector:text --category text -o out.mp4
  python clean.py clip.mp4 --detector vclean.team_detector:opaque --category big -o out.mp4    # a tag, a logo

What each name runs (nothing is trained or changed here):
  text, type2, watermark, big   a U-Net trained with their train.py (dirty-images/detection), weights in
                                <checkpoints>/<name>/best.pt. It gives a probability per pixel, cut at the
                                threshold tuned on their validation set and saved in the checkpoint (as in
                                their predict.py and web UI; --detector-threshold overrides it)
  opaque, translucent           their type 1+4 U-Net (overlay_detector/unet_level1.py, from their PR #27):
                                one pass gives both masks, with their own rule. Weights in
                                <checkpoints>/t14/best.pt (GitHub release t14-night-ep64)

<checkpoints> is DIRTY_CHECKPOINTS (the variable of their web UI), else dirty-images/checkpoints. The weights
are in neither repo: their webapp/README.md ("איפה המשקולות") says where each file is. The type 1+4 code is
looked for in dirty-images/overlay_detector, else in TEAM_OVERLAY_DETECTOR_DIR (a checkout of PR #27's folder).
DETECTOR_DEVICE: cpu / cuda (default: cuda if available). Nothing is written into their repo.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .mask_repair_fill import dirty_images_dir


@contextmanager
def _their_code(*folders: Path):
    """Their folders on sys.path, and no __pycache__ written into their repo while importing."""
    for folder in folders:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        yield
    finally:
        sys.dont_write_bytecode = write_bytecode


def checkpoints_dir() -> Path:
    return Path(os.environ.get("DIRTY_CHECKPOINTS") or dirty_images_dir() / "checkpoints")


def _device() -> str:
    import torch
    return os.environ.get("DETECTOR_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def _weights(name: str) -> Path:
    path = checkpoints_dir() / name / "best.pt"
    if not path.is_file():
        raise FileNotFoundError(f"no weights at {path}: see dirty-images/webapp/README.md for where they are, "
                                "or set DIRTY_CHECKPOINTS")
    return path


class TeamUNet:
    """A U-Net trained with their detection/ code: frame BGR -> probability per pixel (H, W) float32."""

    def __init__(self, name: str):
        self.name = name
        self._net = None

    def _load(self):
        if self._net is None:
            import torch
            from dataclasses import fields

            with _their_code(dirty_images_dir()):
                from detection.configs import DetectorConfig
                from detection.model import Detector, predict
            # as their web UI (webapp/detectors/unet.py): a checkpoint trained on a branch may carry training-only
            # config fields main does not know (type2: target_class); they are dropped, and a field that changes
            # the network itself still fails, as load_state_dict is strict
            device = _device()
            ckpt = torch.load(_weights(self.name), map_location=device, weights_only=False)
            known = {f.name for f in fields(DetectorConfig)}
            model = Detector(DetectorConfig(**{k: v for k, v in ckpt["config"].items() if k in known}),
                             pretrained=False)
            model.load_state_dict(ckpt["state_dict"])
            self._net = model.float().to(device).eval(), float(ckpt["threshold"]), device, predict
        return self._net

    @property
    def threshold(self) -> float:
        """The threshold tuned by the images team, saved in the checkpoint (framedetect reads it)."""
        return self._load()[1]

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        model, _, device, predict = self._load()
        return predict(model, np.ascontiguousarray(frame_bgr[..., ::-1]), device)["prob"]


class TeamType14:
    """Their type 1+4 U-Net: frame BGR -> bool mask of one type (opaque marks, or translucent boxes)."""

    _shared: dict = {}  # one model and one pass per frame for both types

    def __init__(self, key: str):
        self.key = key  # their names: "big" (type 1, opaque) and "see_through" (type 4)

    @classmethod
    def _load(cls):
        if "net" not in cls._shared:
            code = dirty_images_dir() / "overlay_detector"
            if not (code / "unet_level1.py").is_file():
                code = Path(os.environ.get("TEAM_OVERLAY_DETECTOR_DIR", code))
            if not (code / "unet_level1.py").is_file():
                raise FileNotFoundError("their type 1+4 code (overlay_detector/unet_level1.py) comes with their "
                                        "PR #27: merge it, or set TEAM_OVERLAY_DETECTOR_DIR to that folder")
            with _their_code(code):
                import unet_level1
            cls._shared.update(net=unet_level1.load_unet(str(_weights("t14")), _device()),
                               predict=unet_level1.predict_types)
        return cls._shared

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        shared = self._load()
        key = frame_bgr.shape, hash(frame_bgr.tobytes())
        if shared.get("last_key") != key:
            shared["last"], _ = shared["predict"](shared["net"], np.ascontiguousarray(frame_bgr))
            shared["last_key"] = key
        mask = shared["last"].get(self.key)
        return np.zeros(frame_bgr.shape[:2], bool) if mask is None else mask.astype(bool)


text = TeamUNet("text")
type2 = TeamUNet("type2")
watermark = TeamUNet("watermark")
big = TeamUNet("big")
opaque = TeamType14("big")
translucent = TeamType14("see_through")
