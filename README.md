# Multi-Stream Abandoned Object Detection (v2)

Real-time, CPU-only multi-stream abandoned object detection (AOD) combining continuous edge-adaptive static-foreground tracking (Stage 1) with sparse, event-gated neural person verification (Stage 2).

## What's New in `v2`
- **VGA-Normalized Contour Area Bounds (`relative_area=True`):** Scales baseline VGA (`640x480`) bounds `[250, 20000] px^2` proportionally to frame area across quarter-PAL (CAVIAR), VGA/NTSC (ABODA), and PAL (AVSS 2007).
- **Zero-Overhead Owner-Proximity Hold (`owner_proximity=True`):** Reuses cached full-frame person detections to defer alerts when a person stands within `0.5 * person_width` of the candidate box, with zero extra neural forward passes.
- **OpenCV/Ultralytics Thread-Pool Restoration:** Empirically, importing `ultralytics==8.4.216` with `opencv-python==4.10.0` (macOS-27.2.1-arm64, PyTorch 2.15.0) drops `cv2.getNumThreads()` from `10` to `1`. Saving and restoring the thread count around verifier initialization recovers `2.3x-3.1x` Stage-1 CPU throughput.

## Audited Benchmark Results (`results/*.txt`, Locked `v2`)

Base `v1` thresholds (`theta_s=146`, `delta_max=40`) were calibrated on ABODA; `v2` extensions were developed on AVSS 2007 and CAVIAR and applied to ABODA without ABODA-specific `v2` retuning. Event-gated FPS reports detector `process()` compute time (`score_aboda_auto.py`); continuous YOLOv8n FPS is measured in its standalone evaluation loop.

| Dataset & Protocol | Method | TP / FP / FN | Precision [95% CI] | Recall [95% CI] | F1 | Delay (s) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ABODA** *(11 clips, 12 events)* | Continuous YOLOv8n (640 px) | 3 / 2 / 9 | 0.600 [0.23, 0.88] | 0.250 [0.09, 0.53] | 0.353 | 1.5 | 37.1 |
| | Stage-1 MOG2 / KNN | 0/4/12 \| 0/6/12 | 0.000 | 0.000 | 0.000 | — | 717.9 / 721.7 |
| | `v2` Legacy (MobileNet-SSD + YOLOv3-tiny) | 8 / 4 / 4 | 0.667 [0.39, 0.86] | 0.667 [0.39, 0.86] | 0.667 | 1.2 | 428.7 |
| | **`v2` Event-Gated YOLOv8n** | **8 / 3 / 4** | **0.727 [0.43, 0.90]** | **0.667 [0.39, 0.86]** | **0.696** | **1.3** | **435.7** |
| **AVSS 2007** *(Dev, Rule B Masked, 3 events)* | Continuous YOLOv8n (640 px) | 0 / 4 / 3 | 0.000 [0.00, 0.49] | 0.000 [0.00, 0.56] | 0.000 | — | 31.0 |
| | `v2` Legacy | 2 / 2 / 1 | 0.500 [0.15, 0.85] | 0.667 [0.21, 0.94] | 0.571 | 28.6 | 330.4 |
| | **`v2` Event-Gated YOLOv8n** | **2 / 1 / 1** | **0.667 [0.21, 0.94]** | **0.667 [0.21, 0.94]** | **0.667** | **28.6** | **313.1** |
| **CAVIAR** *(Dev, 5 clips; 4 eligible)* | Continuous YOLOv8n (640 px) | 0 / 0 / 5 | 0.000 [0.00, 0.00] | 0.000 [0.00, 0.43] | 0.000 | — | 35.0 |
| | **`v2` Event-Gated YOLOv8n** | **2 / 4 / 3** *(2 / 3 / 2)* | 0.333 *(0.400)* | 0.400 *(0.500)* | **0.364** *(0.444)* | **-1.1** | **748.0** |

Across all 59,116 frames (`results/out_v2_cost_profile.txt`), Stage-2 neural verification executes on **0.130%-0.352%** of frames (see measured 1--12 stream end-to-end concurrent CPU scaling in `results/out_v3_multistream_bench.txt`).

## Quick Start & Verification

```bash
python summarize_results.py results/
python score_aboda_auto.py --mode score --verifier yolov8n --dir ABODA --gt gt_aboda.json --explain
AOD_V1=1 python score_aboda_auto.py --mode score --verifier yolov8n --dir ABODA --gt gt_aboda.json
```

Branch `main` (`v1.0`) remains frozen for `v1` reproducibility; `v2-upgrade` (`v2.0-audited`) holds the audited `v2` release.

## `v3-enhancement` Upgrades & Real Multi-Stream CPU Scaling
- **Canonical Stage-1 HD Scaling (`max_stage1_width=640`):** Downscales `>720 px` HD inputs to `640 px` width for Stage-1 tracking while cropping native full-resolution boxes for Stage-2 YOLOv8n verification (`W <= 720` feeds remain bit-identical to `v2`).
- **Env-Aware Cache Keys (`score_aboda_auto.py`):** Includes all `AOD_*` environment toggles in cache filenames to prevent stale ablation replays.
- **Measured End-to-End Multi-Process Scaling (`benchmark_multistream.py`, `results/out_v3_multistream_bench.txt`):**
  - `720x480` (ABODA): **12 concurrent streams** at **105.0 FPS/stream E2E** (1,260.0 agg. E2E FPS, 483.4 MB peak RSS).
  - `1920x1080` (UNIDATA HD): **8 concurrent streams** at **40.4 FPS/stream E2E** (323.4 agg. E2E FPS, 643.3 MB peak RSS).

### Zero-Shot CDnet 2014 (`intermittentObjectMotion`) Check
- **`sofa` (`320x240`, 2,750f):** `v3` (`961.4 FPS`) and `v3 + Stage-2b` (`1,369.2 FPS`) emit **2 pixel-GT-verified alerts** (`IoU = 0.77, 0.75`, `owner=True`, `0` FP despite 3 motionless seated persons), whereas continuous YOLOv8n (`640px, conf=0.10`) emits `0` alerts at `35.0 FPS` (`results/out_v3_cdnet2014.txt`, `results/out_v3_cdnet2014_diag.txt`).
- **`abandonedBox` (`432x288`, 4,500f):** `0` alerts for both gated `v3` (`940.9 FPS`) and continuous YOLOv8n (`37.0 FPS`); `60` outdoor global reference resets cap the `17x19 px` box dwell at `89` frames (`< 146`).
