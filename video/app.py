#!/usr/bin/env python3
"""Demo UI: upload a dirty video, get it back clean, and see where each pixel came from.

    python video/app.py              # http://localhost:7860
    python video/app.py --share      # also a temporary public link

The overlay mask can be a PNG (white = overlay, the same for all frames), painted over the
first frame, or left out: then it is detected from camera motion (a static camera gives no
evidence). The cleaning is clean.py with the options shown; the before/after grid is
scripts/make_demo.py. Needs gradio (video/requirements.txt).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))
import clean  # noqa: E402
import make_demo  # noqa: E402

EXAMPLES = Path(os.environ.get("DIRTY_IMAGES_DIR", HERE.parent.parent / "dirty-images")) / "videos"
FILL_CHOICES = {"Images team's fixer": "team", "ProPainter (GPU)": "propainter"}


def first_frame(video: str | None) -> np.ndarray | None:
    """The first frame as RGB, to paint the mask on."""
    if not video:
        return None
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def painted_mask(editor: dict | None) -> np.ndarray | None:
    """The strokes painted in the image editor as a bool mask, or None if nothing was painted."""
    if not editor:
        return None
    layers = [np.asarray(layer) for layer in editor.get("layers") or [] if layer is not None]
    if not layers:
        return None
    mask = np.zeros(layers[0].shape[:2], bool)
    for layer in layers:
        mask |= layer[..., 3] > 0 if layer.ndim == 3 and layer.shape[2] == 4 else layer.max(-1) > 0
    return mask if mask.any() else None


def _video_size(video: str) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video))
    size = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return size


def _save_mask(mask: np.ndarray, size: tuple[int, int], path: Path) -> Path:
    """Write a bool / grey / colour mask as a 0/255 PNG of the video's size."""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 3] if mask.shape[2] == 4 else mask.max(-1)
    mask = (mask > 0 if mask.dtype == bool else mask > 127).astype(np.uint8) * 255
    if mask.shape != size:
        mask = cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), mask)
    return path


def clean_video(video: str, mask: str | np.ndarray | None = None, copy: bool = True, alpha: bool = True,
                fill: str = "team", max_frames: int | None = None,
                workdir: str | Path | None = None, category: str | None = None) -> tuple[str, str, str, str]:
    """Clean one video. mask: a PNG path, an array (painted), or None to detect.
    Returns (cleaned video, before/after grid video, confidence video, report text)."""
    work = Path(workdir or tempfile.mkdtemp(prefix="vclean_"))
    work.mkdir(parents=True, exist_ok=True)
    out, vis, raw = work / "cleaned.mp4", work / "confidence.mp4", work / "confidence.npy"
    mask_png = None
    if mask is not None:
        m = cv2.imread(str(mask), cv2.IMREAD_UNCHANGED) if isinstance(mask, (str, Path)) else mask
        if m is None:
            raise ValueError(f"cannot read the mask {mask}")
        mask_png = _save_mask(m, _video_size(video), work / "mask.png")
    args = [str(video), "-o", str(out), "--save-confidence", str(vis), "--save-confidence-raw", str(raw),
            "--method", "temporal" if copy else "spatial", "--fill", fill]
    if category:
        args += ["--category", category]
    if not alpha:
        args.append("--no-alpha")
    if mask_png is not None:
        args += ["--mask", str(mask_png)]
    if max_frames:
        args += ["--max-frames", str(int(max_frames))]
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        code = clean.main(args)
    if code != 0:
        raise RuntimeError(log.getvalue().strip() or f"clean.py failed ({code})")
    grid = work / "before_after.mp4"
    demo_args = ["--dirty", str(video), "--cleaned", str(out), "--confidence", str(raw), "-o", str(grid)]
    if mask_png is not None:
        demo_args += ["--mask", str(mask_png)]
    with contextlib.redirect_stdout(io.StringIO()):
        make_demo.main(demo_args)
    return str(out), str(grid), str(vis), report(log.getvalue(), mask_png is None)


def report(log: str, detected: bool) -> str:
    """clean.py's summary, in words."""
    lines = []
    found = re.search(r"restored \(alpha\): ([\d.]+)% \| copied from other frames: ([\d.]+)% \| invented: ([\d.]+)%", log)
    if found:
        restored, copied, invented = found.groups()
        lines.append(f"**Of the hidden pixels:** {copied}% copied from other frames (green), "
                     f"{restored}% computed back from the frame itself (orange), {invented}% invented (red).")
    timing = re.search(r"done: (\d+) frames in ([\d.]+)s", log)
    if timing:
        lines.append(f"{timing.group(1)} frames in {float(timing.group(2)):.0f} s.")
    if detected:
        share = re.findall(r"motion-based detection: ([\d.]+)% of pixels", log)
        if share:
            lines.append(f"Mask detected from camera motion: {share[0]}% of the frame.")
    for line in log.splitlines():
        if line.startswith(("note:", "warning:")):
            lines.append(f"- {line}")
    return "\n\n".join(lines) or log


def build_ui():
    import gradio as gr

    fills = {k: v for k, v in FILL_CHOICES.items() if v != "propainter" or os.environ.get("PROPAINTER_DIR")}

    def run(video, mask_file, editor, copy, alpha, fill, max_frames, category, progress=gr.Progress()):
        if not video:
            raise gr.Error("Upload a video first.")
        if fills[fill] == "team" and not category:
            raise gr.Error("Choose the overlay type: the images team's fixer needs it.")
        mask = mask_file or painted_mask(editor)
        progress(0.1, desc="cleaning...")
        try:
            return clean_video(video, mask, copy=copy, alpha=alpha, fill=fills[fill],
                               max_frames=max_frames or None, category=category)
        except (RuntimeError, ValueError) as e:
            raise gr.Error(str(e))

    with gr.Blocks(title="Video overlay removal") as ui:
        gr.Markdown("## Video overlay removal\nUpload a video with a burned-in watermark, caption or block. "
                    "Hidden pixels are copied from frames where they are visible, computed back for "
                    "semi-transparent watermarks, and invented only where no frame shows them.")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Dirty video", sources=["upload"])
                category = gr.Radio([("Block or opaque mark", "big"), ("Text", "text"), ("Watermark", "watermark")],
                                    value=None, label="Overlay type (for the images team's fixer)")
                with gr.Tab("Mask: detect"):
                    gr.Markdown("Used when no mask is uploaded or painted in the other tabs: the overlay is "
                                "found because it stays put on the screen while the scene moves. Needs camera "
                                "motion. An uploaded mask wins over a painted one.")
                with gr.Tab("Mask: upload PNG"):
                    mask_file = gr.Image(label="Mask (white = overlay, same for every frame)", type="filepath",
                                         image_mode="L", sources=["upload"])
                with gr.Tab("Mask: paint"):
                    gr.Markdown("Paint tightly over the overlay: the more you cover, the more camera motion "
                                "it takes before a frame shows what is behind it.")
                    editor = gr.ImageEditor(label="Paint over the overlay on the first frame", type="numpy",
                                            brush=gr.Brush(default_size=6, colors=["#ff00ff"], color_mode="fixed"),
                                            sources=[], transforms=[])
                with gr.Accordion("Options", open=False):
                    copy = gr.Checkbox(True, label="Copy hidden pixels from other frames")
                    alpha = gr.Checkbox(True, label="Compute back semi-transparent watermarks (alpha)")
                    fill = gr.Radio(list(fills), value=next(iter(fills)), label="Invent what no frame shows with")
                    max_frames = gr.Number(0, precision=0, label="Only the first N frames (0 = all)")
                go = gr.Button("Clean", variant="primary")
            with gr.Column():
                grid = gr.Video(label="Before / after", autoplay=True, loop=True)
                result = gr.Markdown()
                with gr.Row():
                    cleaned = gr.Video(label="Cleaned video")
                    confidence = gr.Video(label="Where each pixel came from")
                gr.Markdown("Colours: **green** copied from another frame, **orange** computed back, "
                            "**red** invented. Pixels outside the mask are left untouched.")
        video.change(first_frame, video, editor)
        go.click(run, [video, mask_file, editor, copy, alpha, fill, max_frames, category],
                 [cleaned, grid, confidence, result])
        if EXAMPLES.is_dir():
            clips = sorted(EXAMPLES.glob("*/*/dirty.mp4"))
            gr.Examples([[str(c), str(c.parent / "mask.png"), clean.clip_category(c)] for c in clips],
                        [video, mask_file, category],
                        label="The dirtying team's test clips (with their masks)")
    return ui


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", action="store_true", help="also create a temporary public link")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    build_ui().launch(share=a.share, server_port=a.port)
