# Multi-Stream Abandoned Object Detection (v2)

Real-time, CPU-only multi-stream abandoned object detection (AOD) combining continuous edge-adaptive static-foreground tracking (Stage 1) with sparse, event-gated neural person verification (Stage 2).

## What's New in `v2`
- **VGA-Normalized Contour Area Bounds (`relative_area=True`):** Scales baseline VGA (`640x480`) bounds `[250, 20000] px^2` proportionally to frame area—eliminating per-camera pixel tuning across quarter-PAL (CAVIAR), VGA/NTSC (ABODA), and PAL (AVSS 2007).
- **Zero-Overhead Owner-Proximity Hold (`owner_proximity=True`):** Reuses cached full-frame person detections (`_yolo_cache_persons`) to defer alerts when a person stands within `0.5 * person_width` of the candidate box, preventing premature alerts on attended luggage with zero extra neural forward passes.
- **OpenCV/PyTorch Thread-Pool Restoration:** Saves and restores `cv2.getNumThreads()` around `ultralytics` initialization, eliminating a `2.3x-3.1x` Stage-1 OpenCV slowdown on multi-core CPUs.

## Benchmark Results (Apple M-Series CPU, Locked `v2`)

| Dataset (Role & Protocol) | Method | TP / FP / FN | Precision | Recall | F1 | Delay (s) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ABODA** *(Held-Out Test, 12 events)* | Stage-1 MOG2 / KNN | 0 / 4 / 12 \| 0 / 6 / 12 | 0.000 | 0.000 | 0.000 | — | 717.9 / 721.7 |
| | `v2` Legacy (MobileNet-SSD + YOLOv3-tiny) | 8 / 4 / 4 | 0.667 | 0.667 | 0.667 | 1.2 | 428.7 |
| | **`v2` Event-Gated YOLOv8n** | **8 / 3 / 4** | **0.727** | **0.667** | **0.696** | **1.3** | **435.7** |
| **AVSS 2007** *(Dev, Rule B Masked, 3 events)* | Continuous YOLOv8n (640 px) | 0 / 4 / 3 | 0.000 | 0.000 | 0.000 | — | 31.0 |
| | `v2` Legacy | 2 / 2 / 1 | 0.500 | 0.667 | 0.571 | 28.6 | 330.4 |
| | **`v2` Event-Gated YOLOv8n** | **2 / 1 / 1** | **0.667** | **0.667** | **0.667** | **28.6** | **313.1** |
| **CAVIAR** *(Dev, 5 clips; 4 eligible)* | Continuous YOLOv8n (640 px) | 0 / 0 / 5 | 0.000 | 0.000 | 0.000 | — | 35.0 |
| | **`v2` Event-Gated YOLOv8n** | **2 / 4 / 3** *(2 / 3 / 2)* | 0.333 *(0.400)* | 0.400 *(0.500)* | **0.364** *(0.444)* | **-1.1** | **748.0** |

Across all 59,116 benchmark frames, Stage-2 neural verification executes on only **0.130%-0.352%** of frames (`results/out_v2_cost_profile.txt`), sustaining **11-14 concurrent 30 FPS streams** on a single CPU host.

## Quick Start & Reproducing `v2` Benchmarks

```bash
# Default v2 (Event-Gated YOLOv8n) on ABODA
python score_aboda_auto.py --mode score --verifier yolov8n --dir ABODA --gt gt_aboda.json --explain

# AVSS 2007 Official-Abandoned (Rule B) with UAM ignore mask
python score_aboda_auto.py --mode score --verifier yolov8n --dir AVSS2007 \
  --gt gt_avss2007_official_abandoned.json --early-tol-s 0 --max-delay-s 60 \
  --ignore-mask /path/to/AVSSS07_EASY_mask.jpg --explain

# Reproduce v1 behavior for ablation
AOD_V1=1 python score_aboda_auto.py --mode score --verifier yolov8n --dir ABODA --gt gt_aboda.json
```

All committed evaluation logs live under `results/`. Branch `main` (`v1.0`) remains frozen for reproducibility of the `v1` baseline.
