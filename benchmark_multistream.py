#!/usr/bin/env python3
import multiprocessing as mp
import os, resource, time, cv2
from abandoned_object_detector import AbandonedObjectDetector

def _worker(args):
    stream_id, video_path, max_frames, verifier, max_stage1_width = args
    cv2.setNumThreads(1)
    det = AbandonedObjectDetector(
        f"cam{stream_id}",
        verifier=verifier,
        tile_reset=False,
        centroid_assoc=False,
        max_stage1_width=max_stage1_width,
    )
    cv2.setNumThreads(1)

    cap = cv2.VideoCapture(video_path)
    n_f = 0
    t_proc = 0.0
    t_wall0 = time.perf_counter()
    while n_f < max_frames:
        ok, f = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        t0 = time.perf_counter()
        det.process(f)
        t_proc += time.perf_counter() - t0
        n_f += 1
    cap.release()
    t_e2e = time.perf_counter() - t_wall0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return n_f, t_e2e, t_proc, len(det.events), rss_mb

def bench(label, video_path, counts=(1, 2, 4, 8, 12), max_frames=600, verifier="yolov8n", max_stage1_width=640):
    print(f"\n=== End-to-End (Decode + Detect) Concurrent Scaling: {label} ({max_frames}f/stream) ===")
    print(f"{'Streams':>7} | {'E2E Wall':>8} | {'Agg E2E FPS':>11} | {'Per-Stream E2E':>14} | {'Per-Stream Compute':>18} | {'RT @30fps':>9} | {'Peak RSS':>10}")
    print("-" * 96)
    ctx = mp.get_context("spawn")
    for m in counts:
        with ctx.Pool(processes=m) as pool:
            res = pool.map(_worker, [(i, video_path, max_frames, verifier, max_stage1_width) for i in range(m)])
        tot_f = sum(r[0] for r in res)
        max_e2e = max(r[1] for r in res)
        max_proc = max(r[2] for r in res)
        agg_e2e = tot_f / max_e2e
        per_e2e = agg_e2e / m
        per_proc = (tot_f / max_proc) / m
        peak_rss = max(r[4] for r in res)
        rt = "YES" if per_e2e >= 30.0 else "NO"
        print(f"{m:7d} | {max_e2e:7.2f}s | {agg_e2e:11.1f} | {per_e2e:14.1f} | {per_proc:18.1f} | {rt:>9} | {peak_rss:7.1f} MB")

if __name__ == "__main__":
    bench("ABODA VGA/NTSC (720x480)", "ABODA/video1.avi")
    if os.path.exists("UNIDATA_HD/left-behined_item_0001.mp4"):
        bench("UNIDATA Full HD (1920x1080 -> v3 Stage-1 640x360)", "UNIDATA_HD/left-behined_item_0001.mp4")
