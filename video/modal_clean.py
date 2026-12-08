"""Run clean.py on a GPU in Modal (a T4 by default, the target machine), and bring the outputs back.

  modal run video/modal_clean.py --input talk.mp4 --args "--captions temporal --category text"
  modal run video/modal_clean.py --input clip.mp4 --args "--mask-dilate 1" --masks clip_masks.zip ...

What runs there: our code (this folder) and the images team's fixer (dirty-images/mask_repair: the
repo this folder sits in, else ../dirty-images, or DIRTY_IMAGES_DIR), both copied into the image; nothing is written into their repo. The fixer runs
on the GPU (MASK_REPAIR_DEVICE=cuda) with LaMa's weights downloaded into the image once.
Everything else (alignment, copying, caption detection) is OpenCV/numpy on the container's CPUs.

--args       clean.py's arguments, without the input and -o (added here)
--masks      a mask for clean.py's --mask: one PNG, or a zip of a mask folder (PNG per frame)
--out        local folder for the outputs (default outputs/modal/<name of the video>, in this folder):
             cleaned.mp4, conf.npy (raw confidence), masks.zip (with --save-masks), log.txt
--gpu        T4 (default), L4, A10G, A100, ... (modal.com/docs/guide/gpu)
--env        extra environment for clean.py, e.g. "MASK_REPAIR_OPTIONS=wm_trim_padded_mask"
--profile    the Modal profile (workspace) is chosen with MODAL_PROFILE=<name> modal run ...
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# dirty-images: the repo this folder sits in (once merged into it), else a clone next to our repo
DIRTY = Path(os.environ.get("DIRTY_IMAGES_DIR") or next(
    (p for p in HERE.parents if (p / "mask_repair" / "repair_pipeline.py").is_file()), HERE.parent.parent / "dirty-images"))
LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")  # videoio.py writes through ffmpeg (--lossless needs it)
    .pip_install("numpy", "opencv-python-headless", "av", "scikit-image", "scipy", "torch", "tqdm")
    .run_commands("mkdir -p /models", f"python -c \"import torch; torch.hub.download_url_to_file('{LAMA_URL}', "
                  "'/models/big-lama.pt', progress=False)\"")
    .env({"LAMA_MODEL": "/models/big-lama.pt", "MASK_REPAIR_DEVICE": "cuda", "DIRTY_IMAGES_DIR": "/dirty-images",
          "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(HERE, "/app/video", ignore=["__pycache__", "tests", "notebooks", "prompts", "*.md"])
    .add_local_dir(DIRTY / "mask_repair", "/dirty-images/mask_repair", ignore=["__pycache__", "tests"])
)
app = modal.App("video-clean", image=image)


@app.function(gpu="T4", cpu=8, memory=16384, timeout=3 * 3600)
def clean(video: bytes, name: str, args: list[str], masks: tuple[str, bytes] | None = None,
          env: dict | None = None, save_masks: bool = False) -> dict[str, bytes]:
    import io
    import subprocess
    import time
    import zipfile
    import zlib

    work = Path("/tmp/work")
    out = work / "out"
    out.mkdir(parents=True)
    src = work / name
    src.write_bytes(video)
    argv = ["python", "/app/video/clean.py", str(src), "-o", str(out / "cleaned.mp4"),
            "--save-confidence-raw", str(out / "conf.npy"), *args]
    if masks is not None:
        mask_name, data = masks
        if mask_name.endswith(".zip"):
            zipfile.ZipFile(io.BytesIO(data)).extractall(work / "masks")
            argv += ["--mask", str(work / "masks")]
        else:
            (work / mask_name).write_bytes(data)
            argv += ["--mask", str(work / mask_name)]
    if save_masks:
        argv += ["--save-mask", str(work / "saved_masks")]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    start = time.time()
    run = subprocess.run(argv, capture_output=True, text=True, env={**os.environ, **(env or {})})
    log = (f"gpu: {gpu}, cpus: {os.cpu_count()}\n$ {' '.join(argv)}\n{run.stdout}{run.stderr}"
           f"\nexit {run.returncode}, {time.time() - start:.1f} s on Modal\n")
    files = {"log.txt": log.encode()}
    if save_masks and (work / "saved_masks").is_dir():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # PNGs are compressed already
            for f in sorted((work / "saved_masks").iterdir()):
                z.write(f, f.name)
        files["masks.zip"] = buf.getvalue()
    for f in out.iterdir():
        if f.suffix == ".npy":  # the raw confidence map: 1 byte a pixel, mostly zeros
            files[f.name + ".z"] = zlib.compress(f.read_bytes(), 1)
        else:
            files[f.name] = f.read_bytes()
    return files


@app.local_entrypoint()
def main(input: str, args: str = "", out: str = "", masks: str = "", gpu: str = "T4", env: str = "",
         save_masks: bool = False):
    import shlex
    import zlib

    src = Path(input)
    dst = Path(out or HERE / "outputs" / "modal" / src.stem)
    dst.mkdir(parents=True, exist_ok=True)
    extra = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    fn = clean if gpu == "T4" else clean.with_options(gpu=gpu)
    files = fn.remote(src.read_bytes(), src.name, shlex.split(args),
                      (Path(masks).name, Path(masks).read_bytes()) if masks else None, extra, save_masks)
    for name, data in files.items():
        if name.endswith(".z"):
            name, data = name[:-2], zlib.decompress(data)
        (dst / name).write_bytes(data)
    log = files["log.txt"].decode()
    print("\n".join(line for line in log.splitlines() if "Warning" not in line and "warn(" not in line)[-3000:])
    print(f"outputs: {dst}")
