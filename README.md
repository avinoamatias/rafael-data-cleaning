# Rafael Challenge – Automatic Pixel-Level Data Cleaning for AI Training

Hackathon 11 @ JCT Lev Campus.

## The problem
AI models trained on "dirty" data – video/images with burned-in markers, text, lines,
bounding boxes or annotations – perform poorly in the real world. Manual cleaning is slow
and expensive. Goal: an automatic, modular tool that **detects** unwanted overlays and
**restores** the original background underneath, without damaging the real scene content.

## Repo layout
| Folder    | Owner        | Scope |
|-----------|--------------|-------|
| `video/`  | video team   | Overlay removal from video – uses motion & temporal coherence |
| `images/` | images team  | Overlay removal from single images (GAN / diffusion inpainting) |

## Video restoration (plan)
Scope of `video/`: **restoration only** – watermarks, text and blocking boxes that are static
or semi-static. Synthetic dirtying and evaluation (mask quality, restoration quality vs. the
clean source) are owned by other team members.

Key insight: overlays are glued to the **screen**, the scene is glued to the **world**.
When the camera or objects move, the content hidden behind an overlay shows up in other
frames – so for video we can recover *real* pixels instead of hallucinating them.

Cascade – each stage only handles what the previous one left behind:
1. **Detect** – temporal variance, edge persistence, colour/shape priors, OCR text boxes.
2. **Mask** – threshold, morphology, dilation (3–9 px), temporal smoothing; SAM 2 tracking
   for overlays that move a little.
3. **Restore**
   1. Copy real pixels from aligned neighbouring frames (homography / optical flow).
   2. Inverse alpha blending for semi-transparent watermarks (Dekel et al., CVPR 2017):
      opacity fitted from the copies of step 1, then computed back from each frame's own pixels.
   3. Flow-guided video inpainting (ProPainter / E2FGVI) for the remainder.
   4. Spatial inpainting (LaMa) or video diffusion for holes never revealed.
4. **Output** – clean video + per-frame mask + confidence map (restored / copied / hallucinated).

| Module (`video/vclean/`) | In → out |
|---|---|
| `videoio.py` | video file / frame folder ↔ frames, read and written frame by frame; masks (PNG folder, single PNG, mask video) |
| `stream.py` | long videos in chunks that fit `--memory-gb` (default 4), overlapping by `--window` frames: a chunk's edge frames are only copied from, so copying matches a single pass |
| `align.py` | camera motion between any two frames: consecutive steps estimated once in parallel (ORB / optical flow, robust ECC refinement), far pairs composed; scene cuts split the clip |
| `detect.py` | frames → overlay score (screen-fixed vs world-fixed motion test) → mask |
| `framedetect.py` | plugs in the images team's single-image detector (`--detector module:function`): runs it every N frames, fills the frames between, drops detections that move with the scene; probabilities are cut at the detector's own `threshold` (or `--detector-threshold`) |
| `mask.py` | score → clean, dilated, temporally stable binary mask |
| `restore.py` | frames + mask → clean frames + confidence map (copy from frames, alpha inversion, then fill the rest) |
| `alpha.py` | semi-transparent overlay: fits opacity + colour per pixel from the copied background, computes the background back from each frame's own pixels |
| `propainter.py` | runs an external ProPainter clone on what copying left (pads/downscales, chunks long clips) |
| `../clean.py` | CLI: `python video/clean.py dirty.mp4 --mask masks/ -o clean.mp4 --save-confidence conf.mp4` |
| `../app.py` | demo UI (Gradio): upload, mask as PNG / painted / detected, before/after and confidence map |

Tests: `python -m pytest video/tests` (tiny in-memory arrays, no data files).

Status, results on the dirtying team's videos and the to-do list: [`video/STATUS.md`](video/STATUS.md).

## Setup
```bash
cd video
pip install -r requirements.txt
```

### ProPainter (optional, GPU) – `--fill propainter`
ProPainter is licensed for **non-commercial use only** (NTU S-Lab License 1.0), so its code
is not in this repo. On the GPU machine:
```bash
git clone https://github.com/sczhou/ProPainter
pip install -r ProPainter/requirements.txt
export PROPAINTER_DIR=$PWD/ProPainter
python video/clean.py dirty.mp4 --mask masks/ -o clean.mp4 --fill propainter
```
Weights (~200 MB) download on the first run. Defaults are set for our 16 GB Tesla T4: fp16,
frames over 400k pixels (e.g. 1280×720 → 840×472) processed downscaled, 100 frames per run.
These are estimates from ProPainter's memory table, not yet measured on the T4.
Out of memory → lower `--propainter-max-pixels` or `--propainter-chunk`, or pass
`--propainter-args "--neighbor_length 6 --subvideo_length 50"`.
`--method spatial --fill propainter` runs ProPainter alone (no copying first), as a baseline.
`video/scripts/t4_propainter.sh` runs the six test videos this way on the T4, records time and peak
GPU memory, and scores the output with the dirtying team's `evaluate.py` (header of the script).
