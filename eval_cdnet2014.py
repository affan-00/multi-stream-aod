#!/usr/bin/env python3
import os, time, zipfile, cv2
import numpy as np
from pathlib import Path
from abandoned_object_detector import AbandonedObjectDetector, iou

cd_root = Path.home() / "Downloads" / "aod_datasets" / "cdnet"
cd_root.mkdir(parents=True, exist_ok=True)
dl = Path.home() / "Downloads"

def find_targets():
    found = {}
    for base in (cd_root, dl):
        if not base.exists():
            continue
        for root, dirs, _ in os.walk(base):
            if Path(root).name.startswith("."):
                dirs[:] = []
                continue
            low = Path(root).name.lower()
            if low in ("abandonedbox", "sofa") and (Path(root) / "input").is_dir():
                found.setdefault(low, Path(root))
                dirs[:] = []
    return [found[k] for k in ("abandonedbox", "sofa") if k in found]

targets = find_targets()

if len(targets) < 2:
    zips = sorted(
        list(cd_root.glob("*.zip")) + list(dl.glob("*.zip")),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    print(f"Checking {len(zips)} zip archive(s) in Downloads/cdnet...")
    for zp in zips:
        print(f"  Inspecting {zp.name} ({zp.stat().st_size / (1024**3):.2f} GB)...", flush=True)
        try:
            with zipfile.ZipFile(zp) as zf:
                names = zf.namelist()
                members = [
                    n for n in names
                    if ("/abandonedbox/" in n.lower() or n.lower().startswith("abandonedbox/")
                        or "/sofa/" in n.lower() or n.lower().startswith("sofa/"))
                ]
                if members:
                    print(f"  Extracting {len(members)} files (abandonedBox & sofa only) -> {cd_root} ...", flush=True)
                    zf.extractall(cd_root, members=members)
                    break
        except zipfile.BadZipFile:
            print(f"  Skipped invalid/incomplete zip: {zp.name}")
    targets = find_targets()

if not targets:
    print("Top recent items in ~/Downloads:")
    for p in sorted(dl.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:10]:
        sz = p.stat().st_size / (1024**2) if p.is_file() else -1
        print(f"  {p.name} ({'DIR' if p.is_dir() else f'{sz:.1f} MB'})")
    raise SystemExit("ERROR: Could not locate abandonedBox or sofa.")

print(f"Found targets: {[str(t) for t in targets]}", flush=True)
weights_pt = str(Path("weights/yolov8n_luggage.pt").resolve())
log = ["=== CDnet 2014 Zero-Shot Evaluation (Locked v3 YOLOv8n vs. v3 + Stage-2b) ==="]

def eval_gt_mask(gt_dir: Path, frame_no: int, bbox):
    gt_p = gt_dir / f"gt{frame_no:06d}.png"
    if not gt_p.exists():
        return None
    m = cv2.imread(str(gt_p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    fg = (m == 255).astype(np.uint8)
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
    x2, y2 = min(m.shape[1], x2), min(m.shape[0], y2)
    crop = fg[y1:y2, x1:x2]
    fg_frac = float(crop.mean()) if crop.size else 0.0
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    best_iou = 0.0
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        gx, gy, gw, gh = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        best_iou = max(best_iou, iou(bbox, [gx, gy, gx + gw, gy + gh]))
    gt_later = gt_dir / f"gt{frame_no + 150:06d}.png"
    persist_frac = -1.0
    if gt_later.exists():
        m2 = cv2.imread(str(gt_later), cv2.IMREAD_GRAYSCALE)
        if m2 is not None:
            fg2 = (m2 == 255).astype(np.uint8)
            c2 = fg2[y1:y2, x1:x2]
            persist_frac = float(c2.mean()) if c2.size else 0.0
    return fg_frac, best_iou, persist_frac

for label, lug_path in [("v3_yolov8n", None), ("v3_yolov8n_stage2b", weights_pt)]:
    print(f"\n--- {label} ---", flush=True)
    log.append(f"\n--- {label} ---")
    tot_f, tot_t = 0, 0.0
    for seq in targets:
        in_frames = sorted((seq / "input").glob("in*.jpg")) or sorted((seq / "input").glob("*.png"))
        gt_dir = seq / "groundtruth"
        roi_txt = seq / "temporalROI.txt"
        troi = roi_txt.read_text().strip() if roi_txt.exists() else "N/A"
        first = cv2.imread(str(in_frames[0]))
        h, w = first.shape[:2]

        det = AbandonedObjectDetector(
            seq.name,
            verifier="yolov8n",
            luggage_model=lug_path,
            luggage_conf=0.25,
            luggage_mode="either",
        )
        tp = 0.0
        for fp in in_frames:
            img = cv2.imread(str(fp))
            t0 = time.perf_counter()
            det.process(img)
            tp += time.perf_counter() - t0

        nf = len(in_frames)
        tot_f += nf
        tot_t += tp
        hdr = f"  {seq.name} ({w}x{h}, {nf}f, temporalROI={troi}) -> {nf/tp:.1f} FPS | alerts={len(det.events)}"
        print(hdr, flush=True)
        log.append(hdr)
        for e in det.events:
            res = eval_gt_mask(gt_dir, e["frame_no"], e["bbox"]) if gt_dir.exists() else None
            if res is not None:
                fg_f, biou, pf = res
                aline = (
                    f"    ALERT f={e['frame_no']:4d} bbox={e['bbox']} owner={e['owner_bbox'] is not None} "
                    f"| gt_fg={fg_f:.2f} max_comp_iou={biou:.2f} fg@+150f={pf:.2f}"
                )
            else:
                aline = f"    ALERT f={e['frame_no']:4d} bbox={e['bbox']} owner={e['owner_bbox'] is not None}"
            print(aline, flush=True)
            log.append(aline)
    ov = f"  OVERALL {label}: {tot_f} frames | {tot_f/tot_t:.1f} FPS"
    print(ov, flush=True)
    log.append(ov)

out_p = Path("results/out_v3_cdnet2014.txt")
out_p.write_text("\n".join(log) + "\n", encoding="utf-8")
print(f"\nSaved {out_p}")
