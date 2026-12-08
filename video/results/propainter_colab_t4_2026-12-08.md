# ProPainter results: Colab T4 run (Task 4)

Copied from the Colab screen (outputs of steps 4 and 5) after the session disconnected.
The file `propainter_results.zip` itself could not be recovered, so `summary.csv`, `per_video.csv` and `logs/` are missing.
Everything below was transcribed from the screen.

## Run details
- Started 2026-12-07 23:46 UTC, fill=propainter, cameras='moving', baseline=1, extra='', commit `dbfae8f`
- Tesla T4, 15360 MiB, driver 580.82.07, torch 2.14.1+cu130, cuda True
- All six runs: exit 0. No out-of-memory errors (peak GPU about 12.2–12.7 GB of 15.36 GB)

## summary.txt (log from step 4)
```
text_moving exit 0 762 s peak GPU 12653 MiB
  masked pixels: 1,349,750 | restored (alpha): 33.1% | copied from other frames: 61.8% | invented: 5.1% | align 57.3s, temporal 27.7s, alpha 0.9s, propainter 656.3s
  note: semi-transparent overlay: opacity fitted at 1,788 pixels (median alpha 0.54)
text_moving_alone exit 0 674 s peak GPU 12553 MiB
  masked pixels: 1,349,750 | restored (alpha): 0.0% | copied from other frames: 0.0% | invented: 100.0% | propainter 656.5s
big_moving exit 0 493 s peak GPU 12225 MiB
  masked pixels: 2,301,250 | restored (alpha): 6.3% | copied from other frames: 86.6% | invented: 7.1% | align 75.6s, temporal 16.1s, alpha 1.5s, propainter 381.3s
  note: semi-transparent overlay: opacity fitted at 583 pixels (median alpha 0.00)
big_moving_alone exit 0 674 s peak GPU 12553 MiB
  masked pixels: 2,301,250 | restored (alpha): 0.0% | copied from other frames: 0.0% | invented: 100.0% | propainter 656.8s
watermark_moving exit 0 829 s peak GPU 12653 MiB
  masked pixels: 8,046,750 | restored (alpha): 83.0% | copied from other frames: 16.6% | invented: 0.4% | align 70.7s, temporal 90.0s, alpha 6.1s, propainter 643.2s
  note: semi-transparent overlay: opacity fitted at 26,708 pixels (median alpha 0.02)
watermark_moving_alone exit 0 676 s peak GPU 12553 MiB
  masked pixels: 8,046,750 | restored (alpha): 0.0% | copied from other frames: 0.0% | invented: 100.0% | propainter 657.9s
```

## Headline: cleaning score (0–100)

| video | cascade_propainter | propainter_alone | gt_mask+opencv | gt_jitter+opencv | do_nothing |
|---|---|---|---|---|---|
| text | **77.39 B** | 77.45 B | 68.40 C | 54.24 C | 0.00 D |
| big | **91.80 A** | 84.18 B | 53.81 C | 46.80 D | 0.00 D |
| watermark | **60.63 C** | 51.35 C | 37.87 D | 33.55 D | 0.00 D |

## Video evaluation report (report.md)
Scores are 0–100 (grade A >= 85, B >= 70, C >= 50, D below that).
- frame: the mean per-frame score of the image evaluator.
- worst: the 10th-percentile frame.
- flicker: the share of the dirt area that switches between consecutive frames.
- warp_excess: the warping error (in gray levels) that the cleaning added over the clean video.

All rows are camera = moving.

### text
**Mask**

| method | grade | score | frame_score | worst_score | flicker | iou_mean | iou_std | unstable_pct | sometimes_missed_pct | frame_object_recall | frame_small_object_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| gt_mask+opencv | A | 100.000 | 100.000 | 100.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| gt_jitter+opencv | B | 75.440 | 94.398 | 93.990 | 0.250 | 0.651 | 0.034 | 58.196 | 31.813 | 1.000 | 1.000 |

**Cleaning**

| method | grade | score | frame_score | worst_score | warp_excess | warp_err_clean | tflicker | frame_ghost_edges_pct |
|---|---|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 0.000 | 0.000 | 13.029 | 2.273 | 5.582 | 100.000 |
| gt_mask+opencv | C | 68.400 | 74.536 | 71.686 | 1.839 | 2.273 | 7.163 | 3.883 |
| gt_jitter+opencv | C | 54.240 | 69.768 | 66.104 | 5.153 | 2.273 | 9.960 | 8.013 |
| cascade_propainter | B | 77.390 | 81.406 | 79.386 | 1.096 | 2.273 | 4.724 | 10.030 |
| propainter_alone | B | 77.450 | 78.452 | 76.368 | 0.212 | 2.273 | 6.756 | 4.011 |

**Joint**

| method | grade | score | missed_dirt_pct | residual_from_missed_pct | residual_from_hit_pct | main_fault |
|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 100.000 | 100.000 | 0.000 | detection |
| gt_mask+opencv | B | 81.040 | 0.000 | 0.000 | 100.000 | cleaning |
| gt_jitter+opencv | C | 62.720 | 10.807 | 29.688 | 70.312 | both |

### big
**Mask**

| method | grade | score | frame_score | worst_score | flicker | iou_mean | iou_std | unstable_pct | sometimes_missed_pct | frame_thin_recall | element_jump |
|---|---|---|---|---|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| gt_mask+opencv | A | 100.000 | 100.000 | 100.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| gt_jitter+opencv | B | 72.220 | 90.671 | 89.100 | 0.074 | 0.939 | 0.019 | 12.167 | 4.354 | 0.887 | 0.000 |

**Cleaning**

| method | grade | score | frame_score | worst_score | warp_excess | warp_err_clean | tflicker | frame_texture_ratio |
|---|---|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 0.000 | 0.000 | 1.473 | 3.006 | 12.705 | 0.236 |
| gt_mask+opencv | C | 53.810 | 66.780 | 50.562 | 3.785 | 3.006 | 15.355 | 0.405 |
| gt_jitter+opencv | D | 46.800 | 65.502 | 49.958 | 6.630 | 3.006 | 17.868 | 0.393 |
| cascade_propainter | A | 91.800 | 92.476 | 87.998 | 0.000 | 3.006 | 4.766 | 0.899 |
| propainter_alone | B | 84.180 | 86.125 | 78.504 | 0.222 | 3.006 | 9.570 | 0.788 |

**Joint**

| method | grade | score | missed_dirt_pct | residual_from_missed_pct | residual_from_hit_pct | main_fault |
|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 100.000 | 100.000 | 0.000 | detection |
| gt_mask+opencv | B | 72.290 | 0.000 | 0.000 | 100.000 | cleaning |
| gt_jitter+opencv | C | 56.970 | 2.596 | 0.650 | 99.350 | cleaning |

### watermark
**Mask**

| method | grade | score | frame_score | worst_score | flicker | iou_mean | iou_std | unstable_pct | sometimes_missed_pct | frame_weighted_recall | frame_grid_coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| gt_mask+opencv | A | 100.000 | 100.000 | 100.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| gt_jitter+opencv | D | 40.430 | 52.676 | 44.100 | 0.794 | 0.458 | 0.029 | 78.833 | 56.855 | 0.746 | 0.325 |

**Cleaning**

| method | grade | score | frame_score | worst_score | warp_excess | warp_err_clean | tflicker | frame_psnr_w |
|---|---|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 0.000 | 0.000 | 8.589 | 2.175 | 3.199 | 17.817 |
| gt_mask+opencv | D | 37.870 | 46.706 | 43.520 | 2.864 | 2.175 | 6.457 | 21.470 |
| gt_jitter+opencv | D | 33.550 | 47.618 | 33.218 | 6.854 | 2.175 | 10.833 | 22.093 |
| cascade_propainter | C | 60.630 | 66.768 | 66.054 | 1.444 | 2.175 | 3.220 | 32.621 |
| propainter_alone | C | 51.350 | 54.692 | 46.910 | 0.635 | 2.175 | 6.146 | 24.824 |

**Joint**

| method | grade | score | missed_dirt_pct | residual_from_missed_pct | residual_from_hit_pct | main_fault |
|---|---|---|---|---|---|---|
| do_nothing | D | 0.000 | 100.000 | 100.000 | 0.000 | detection |
| gt_mask+opencv | C | 62.720 | 0.000 | 0.000 | 100.000 | cleaning |
| gt_jitter+opencv | D | 36.300 | 16.483 | 32.211 | 67.789 | both |

Note: the Joint tables include only the mask methods (do_nothing, gt_mask, gt_jitter), not cascade_propainter or propainter_alone.
