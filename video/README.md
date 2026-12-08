# Video repair (`video/`)

Scope: **restoration only** – watermarks, text and blocking boxes that are static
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
   3. Send remaining holes to the images team's single-image fixer. The same fixer handles the entire mask in spatial mode.
      A stable hole can reuse its previous fill. `--fill telea` uses OpenCV instead (no model).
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
| `shots.py` | shot cuts from whole-frame change (`--shot-cuts`): no stage aligns, copies or reuses a fill across a cut |
| `captions.py` | burned-in captions that change every moment (`--captions temporal\|detector`): one mask per caption, from temporal cues (what switches again and again in one strip, in the captions' colour); text fixed all along a shot stays |
| `clean.py` | CLI: `python video/clean.py dirty.mp4 --mask masks/ -o clean.mp4 --save-confidence conf.mp4` |
| `app.py` | demo UI (Gradio): upload, mask as PNG / painted / detected, before/after and confidence map |

Tests: `python -m pytest video/tests` (tiny in-memory arrays, no data files).

Status, results on the dirtying team's videos and the to-do list: [`STATUS.md`](STATUS.md).

## Setup
```bash
pip install -r video/requirements.txt
```

The default fill is the images team's fixer (`mask_repair/` of dirty-images). It is found by itself:
in the repo this folder sits in, else in a `dirty-images` clone next to this repo, else at
`DIRTY_IMAGES_DIR`. Install its requirements too (`mask_repair/requirements.txt`). It loads its
weights when first needed (`LAMA_MODEL` can point to a local copy). From the repository root:

```bash
python video/clean.py clip.mp4 --mask mask.png --category watermark -o cleaned.mp4
```

Captions that change every moment (subtitles), no mask needed (with `--fill telea`, the same in
`video/notebooks/captions_colab.ipynb` on Colab):

```bash
python video/clean.py talk.mp4 --captions temporal --category text -o cleaned.mp4 --save-confidence-raw conf.npy
python video/scripts/captions_review.py --dirty talk.mp4 --cleaned cleaned.mp4 --confidence conf.npy \
    -o before_after.mp4 --zoom caption_strip.png
```
With `--captions`, each copy is checked per 24 px strip of the caption (`--region-px`), so a
caption over a moving person is not copied whole from a frame with another pose.
`--source-margin 3` also leaves out the faint glow around other frames' captions (off by default).

Use `--category text`, `watermark` or `big` (blocks and opaque marks). The CLI reads the
category from `<category>/<static|moving>/` for the team's clips. Other unlabelled inputs
use the opaque setting. The demo has an overlay type selector. Use `--fill telea` to
reproduce the OpenCV reference runs.

## The images team's trained detectors
`--detector vclean.team_detector:<name>` runs one of the images team's U-Nets on the frames (their code and
weights, as in their web UI): `text`, `type2`, `watermark`, `big` (trained with their `detection/`), and
`opaque` / `translucent` (their type 1+4 net, PR #27). Weights are read from `DIRTY_CHECKPOINTS/<name>/best.pt`
(default: dirty-images' `checkpoints/`); their `webapp/README.md` says where each file is. With
`--captions detector`, the U-Net says where text is and the temporal cues say which of it is a caption.

## GPU on Modal
`video/modal_clean.py` runs `clean.py` on a Modal GPU (T4 by default) and brings the outputs back:
```bash
MODAL_PROFILE=<profile> modal run video/modal_clean.py --input clip.mp4 --args "--captions temporal --category text"
```

## No ProPainter
ProPainter is licensed for **non-commercial use only** (NTU S-Lab License 1.0), so we do not use it:
`--fill propainter` was removed (8/12/2026). Everything here runs without it: copying from other
frames, alpha inversion, and the images team's fixer (LaMa, Apache-2.0) or OpenCV for the rest.
