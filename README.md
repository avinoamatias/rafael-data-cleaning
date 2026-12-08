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

## The video part
Everything is in [`video/`](video/): how it works, how to run it and the results are in
[`video/README.md`](video/README.md) and [`video/STATUS.md`](video/STATUS.md).
