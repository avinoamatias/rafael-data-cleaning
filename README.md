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

## Video pipeline (plan)
Key insight: overlays are glued to the **screen**, the scene is glued to the **world**.
When the camera or objects move, the content hidden behind an overlay shows up in other
frames – so for video we can recover *real* pixels instead of hallucinating them.

1. **Synthetic data** – take clean videos, burn in random overlays (text, timestamps,
   boxes, lines, crosshairs, logos) and save the exact masks → free ground truth for
   training and evaluation.
2. **Detection (mask per frame)**
   - Temporal statistics: overlay pixels are static/low-variance while the scene changes.
   - Optical flow (Farneback → RAFT): pixels whose motion disagrees with the scene motion.
   - Color / shape priors: saturated marker colors (HSV), Hough lines, rectangles.
   - Text detector (EasyOCR / PaddleOCR) for captions and timestamps.
   - User-defined templates (color, shape, text) to choose what to remove.
3. **Restoration**
   - Flow-guided temporal propagation: fill masked pixels from neighbouring frames.
   - Leftover holes: spatial inpainting (OpenCV Telea → LaMa), or a full video
     inpainting model (ProPainter / E2FGVI).
4. **Evaluation** – mask IoU for detection; PSNR / SSIM / LPIPS vs. clean reference;
   temporal consistency (flow warping error) to catch flicker.
5. **UI** – Gradio app: upload video, pick overlay types, before/after side by side.

## Setup
```bash
cd video
pip install -r requirements.txt
```
