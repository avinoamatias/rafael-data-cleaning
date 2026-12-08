"""The images team's single-image fixer as the fill stage (--inpainter).

The fixer is `mask_repair/` in the dirtying team's repo (aviadhadad1234-hash/dirty-images),
found in the repo our folder sits in, else cloned next to our repo (../dirty-images), else
at DIRTY_IMAGES_DIR. It is not
ours: this module only adapts its interface to ours, and writes nothing into that repo.

  theirs:  ImageRepairPipeline(backend).repair(frame BGR, class map)   0 clean, 1 opaque,
           2 text, 3 watermark (a watermark is computed back by the fixer itself, from the
           pixels around the mask; the rest is inpainted by the backend)
  ours:    fill(frame BGR, mask 0/255) -> frame   (vclean/inpainter.py)

A mask carries no type, so there is one class per type: the type of a clip is known from
its folder (videos/<text|big|watermark>/...), see CLASS_FOR_CATEGORY.

  python clean.py dirty.mp4 --mask mask.png -o out.mp4 --inpainter vclean.mask_repair_fill:Watermark

--inpainter builds the class without arguments, so the backend comes from the environment:
  MASK_REPAIR_BACKEND  lama (default, their best; slow on CPU), lama-fast, migan, opencv
  MASK_REPAIR_DEVICE   cpu / cuda (default: cuda if available)
  MASK_REPAIR_FIT      exact (default: only pixels in the mask change) or loose
  MASK_REPAIR_OPTIONS  their opt-in switches to turn on, comma-separated RepairConfig fields; default
                       DEFAULT_OPTIONS below (all five that helped us), "none" for none
LaMa's weights (~200MB) download on first use, or come from LAMA_MODEL.
The pipeline (and the model in it) is built once per process and shared by the classes.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np



def _default_dir() -> Path:
    """dirty-images: the repo our folder sits in (once merged into it), else a clone next to our repo."""
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        if (parent / "mask_repair" / "repair_pipeline.py").is_file():
            return parent
    return here.parents[2] / "dirty-images"


DEFAULT_DIR = _default_dir()
CLASS_FOR_CATEGORY = {"big": "Opaque", "text": "Text", "watermark": "Watermark"}
# their opt-in switches we turn on (8/12: watermark, static camera 40.1 -> 77.7 in the official evaluator;
# text and blocks unchanged). MASK_REPAIR_OPTIONS replaces the list; "none" turns all of them off.
DEFAULT_OPTIONS = "translucent_big,wm_thin_strokes,wm_preserve_background,wm_trim_padded_mask,wm_fallback_ns"

_pipelines: dict[tuple, object] = {}


def dirty_images_dir() -> Path:
    path = Path(os.environ.get("DIRTY_IMAGES_DIR", DEFAULT_DIR))
    if not (path / "mask_repair" / "repair_pipeline.py").is_file():
        raise FileNotFoundError(f"the images team's fixer is not at {path / 'mask_repair'}: clone "
                                "aviadhadad1234-hash/dirty-images there or set DIRTY_IMAGES_DIR")
    return path


def settings() -> tuple[str, str | None, str, tuple[str, ...]]:
    raw = os.environ.get("MASK_REPAIR_OPTIONS", DEFAULT_OPTIONS)
    options = () if raw.strip().lower() == "none" else tuple(sorted(o.strip() for o in raw.split(",") if o.strip()))
    return (os.environ.get("MASK_REPAIR_BACKEND", "lama"), os.environ.get("MASK_REPAIR_DEVICE") or None,
            os.environ.get("MASK_REPAIR_FIT", "exact"), options)


def pipeline():
    """Their ImageRepairPipeline for the current settings, built on first use."""
    key = settings()
    if key not in _pipelines:
        root = str(dirty_images_dir())
        if root not in sys.path:
            sys.path.insert(0, root)
        write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in their repo
        try:
            from mask_repair.fast_backends import make_backend
            from mask_repair.repair_pipeline import ImageRepairPipeline, RepairConfig
        finally:
            sys.dont_write_bytecode = write_bytecode

        backend, device, fit, options = key
        unknown = [o for o in options if not isinstance(getattr(RepairConfig, o, None), bool)]
        if unknown:
            raise ValueError(f"MASK_REPAIR_OPTIONS: not an on/off switch of the fixer: {', '.join(unknown)}")
        config = RepairConfig.for_masks(fit, **dict.fromkeys(options, True))
        _pipelines[key] = ImageRepairPipeline(make_backend(backend, device=device), config)
    return _pipelines[key]


class _Fixer:
    CLASS_VALUE = 0  # the fixer's type for every pixel of the mask

    def __init__(self) -> None:
        self._pipeline = pipeline()  # loads the model now, before the slow part of clean.py
        self.runs = 0
        self.totals: Counter = Counter()  # summed over runs: watermark parts computed back / inpainted

    def __call__(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        class_map = np.where(mask > 0, self.CLASS_VALUE, 0).astype(np.uint8)
        out = self._pipeline.repair(frame, class_map)
        self.runs += 1
        report = self._pipeline.last_report
        for key in ("wm_components", "wm_inverted", "wm_fallback", "seconds"):
            self.totals[key] += report.get(key) or 0
        return out

    def summary(self) -> str:
        backend, _, fit, options = settings()
        text = (f"images team's fixer ({', '.join((backend, fit, *options))}): "
                f"{self.runs} runs, {self.totals['seconds']:.1f} s")
        if self.CLASS_VALUE == 3 and self.totals["wm_components"]:
            text += (f"; watermark parts computed back {self.totals['wm_inverted']:,}, "
                     f"inpainted {self.totals['wm_fallback']:,}")
        return text


class Opaque(_Fixer):
    """Blocks, crosshairs, lines, arrows (videos/big)."""
    CLASS_VALUE = 1


class Text(_Fixer):
    """Burned-in text (videos/text)."""
    CLASS_VALUE = 2


class Watermark(_Fixer):
    """Semi-transparent watermark (videos/watermark): the fixer computes it back where it can."""
    CLASS_VALUE = 3


def clip_category(path: str | Path) -> str | None:
    """The type of dirt from the dirtying team's <category>/<static|moving>/ layout, else None:
    a guess would silently send a watermark to the fixer as a block (no computing back)."""
    clip = Path(path)
    for parent in (clip, *clip.parents):
        if parent.name in ("moving", "static") and parent.parent.name in CLASS_FOR_CATEGORY:
            return parent.parent.name
    return None
