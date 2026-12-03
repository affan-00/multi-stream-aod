import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from detector import Detector


def iou(box_a: List[int], box_b: List[int]) -> float:
    """Intersection-over-Union of two [x1, y1, x2, y2] boxes."""
    xA, yA = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xB, yB = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    areaA = (box_a[2] - box_a[0] + 1) * (box_a[3] - box_a[1] + 1)
    areaB = (box_b[2] - box_b[0] + 1) * (box_b[3] - box_b[1] + 1)
    denom = areaA + areaB - inter
    return inter / denom if denom > 0 else 0.0


def containment(inner_box: List[int], outer_box: List[int]) -> float:
    """Fraction of inner_box area contained inside outer_box."""
    xA, yA = max(inner_box[0], outer_box[0]), max(inner_box[1], outer_box[1])
    xB, yB = min(inner_box[2], outer_box[2]), min(inner_box[3], outer_box[3])
    inter = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    area_in = (inner_box[2] - inner_box[0] + 1) * (inner_box[3] - inner_box[1] + 1)
    return inter / area_in if area_in > 0 else 0.0


@dataclass
class TrackedObject:
    idx: int
    center: Tuple[int, int]
    dim: List[int]
    frames: List[int] = field(default_factory=list)
    first_center: Optional[Tuple[int, int]] = None
    is_abandoned: bool = False
    owner_box: Optional[List[int]] = None
    drift_lock_delay: int = 30
    _locked_center: Optional[Tuple[int, int]] = None
    _last_classify_frame: int = -10_000

    def __post_init__(self):
        if self.first_center is None:
            self.first_center = self.center

    def update(self, frame_no: int, dim: List[int], center: Tuple[int, int]):
        self.frames.append(frame_no)
        self.dim = dim
        self.center = center
        if self._locked_center is None and self.static_count >= self.drift_lock_delay:
            self._locked_center = center

    @property
    def last_frame(self) -> int:
        return self.frames[-1]

    @property
    def static_count(self) -> int:
        return len(self.frames)

    @property
    def drift(self) -> float:
        ref = self._locked_center if self._locked_center is not None else self.first_center
        dx = self.center[0] - ref[0]
        dy = self.center[1] - ref[1]
        return (dx * dx + dy * dy) ** 0.5

    def __str__(self):
        return f"id:{self.idx} c:{self.center} f:{self.static_count} l:{self.last_frame}"


class AbandonedObjectDetector:
    MOBILENET_CLASSES = [
        "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
        "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
        "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
        "train", "tvmonitor",
    ]

    def __init__(
        self,
        camera_id: str,
        yolo_dir: str = "yolo",
        mobilenet_prototxt: str = "mobilenet_data/MobileNetSSD_deploy.prototxt.txt",
        mobilenet_model: str = "mobilenet_data/MobileNetSSD_deploy.caffemodel",
        static_frame_threshold: int = 146,
        stale_after: int = 20,
        warmup_frames: int = 15,
        min_contour_area: int = 250,
        max_contour_area: int = 20000,
        iou_match_thresh: float = 0.40,
        max_center_drift: float = 40.0,
        drift_lock_delay: int = 30,
        reclassify_interval: int = 20,
        canny_low: int = 16,
        canny_high: int = 162,
        background_method: str = "edge_adaptive",
        mog2_history: int = 500,
        mog2_var_threshold: float = 24.0,
        mog2_learning_rate: float = -1,
        detect_shadows: bool = True,
        detection_confidence: float = 0.30,
        nms_threshold: float = 0.10,
        history_len: int = 200,
        history_stride: int = 5,
        alerts_dir: str = "alerts",
        verifier: str = "legacy",
        yolov8_model: str = "yolov8n.pt",
        yolov8_imgsz: int = 416,
        relative_area: bool = True,
        owner_proximity: bool = True,
        max_stage1_width: int = 640,
        tile_reset: bool = False,
        centroid_assoc: bool = False,
        luggage_model: Optional[str] = None,
        luggage_conf: float = 0.25,
        luggage_mode: str = "either",
    ):
        self.camera_id = camera_id
        self.static_frame_threshold = static_frame_threshold
        self.stale_after = stale_after
        self.warmup_frames = warmup_frames
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.iou_match_thresh = iou_match_thresh
        self.max_center_drift = max_center_drift
        self.drift_lock_delay = drift_lock_delay
        self.reclassify_interval = reclassify_interval
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_confidence = detection_confidence
        self.mog2_learning_rate = mog2_learning_rate
        self.history_stride = history_stride
        self.alerts_dir = alerts_dir
        self.background_method = background_method
        self.detect_shadows = detect_shadows
        self.relative_area = relative_area
        self.owner_proximity = owner_proximity
        self.max_stage1_width = max_stage1_width
        self.tile_reset = tile_reset
        self.centroid_assoc = centroid_assoc
        self.luggage_model_path = luggage_model
        self.luggage_conf = luggage_conf
        self.luggage_mode = luggage_mode

        if background_method == "mog2":
            self._bg_sub = cv2.createBackgroundSubtractorMOG2(
                history=mog2_history, varThreshold=mog2_var_threshold, detectShadows=detect_shadows
            )
        elif background_method == "knn":
            self._bg_sub = cv2.createBackgroundSubtractorKNN(
                history=mog2_history, detectShadows=detect_shadows
            )
        elif background_method in ("edge_adaptive", "first_frame"):
            self._bg_sub = None
        else:
            raise ValueError(
                f"unknown background_method {background_method!r}; "
                "use 'edge_adaptive', 'first_frame', 'mog2', or 'knn'"
            )

        self.verifier = verifier
        self.yolov8_imgsz = yolov8_imgsz
        if verifier == "legacy":
            self.mobilenet = cv2.dnn.readNetFromCaffe(mobilenet_prototxt, mobilenet_model)
            self.yolo = Detector(yolo_dir, detection_confidence, nms_threshold)
            labels_path = os.path.join(yolo_dir, "coco.names")
            with open(labels_path, "r", encoding="utf-8") as f:
                self.yolo_labels = f.read().strip().split("\n")
            self._yolov8 = None
        elif verifier == "yolov8n":
            prev_cv2_threads = cv2.getNumThreads()
            from ultralytics import YOLO
            self.mobilenet = None
            self.yolo = None
            self.yolo_labels = ["person"]
            self._yolov8 = YOLO(yolov8_model)
            cv2.setNumThreads(prev_cv2_threads)
        else:
            raise ValueError(f"unknown verifier {verifier!r}; use 'legacy' or 'yolov8n'")

        self._first_frame: Optional[np.ndarray] = None
        self._ref_gray: Optional[np.ndarray] = None
        self._ref_edges: Optional[np.ndarray] = None
        self._next_idx = 0
        self.tracked_objects: List[TrackedObject] = []
        self.frame_no = 0
        self.events: List[dict] = []
        self._history: deque = deque(maxlen=history_len)
        self._votes: Dict[int, List[int]] = {}
        self._yolo_cache_frame = -1
        self._yolo_cache_persons: List[List[int]] = []
        self._luggage_cache_frame = -1
        self._luggage_cache_boxes: List[List[int]] = []
        if luggage_model:
            prev_cv2_threads = cv2.getNumThreads()
            from ultralytics import YOLO
            self._luggage_net = YOLO(luggage_model)
            cv2.setNumThreads(prev_cv2_threads)
        else:
            self._luggage_net = None

    def _reset_ref(self, gray: np.ndarray):
        self._ref_gray = gray.copy()
        self._ref_edges = cv2.dilate(cv2.Canny(gray, 60, 150), np.ones((3, 3), np.uint8))

    def _segment(self, frame: np.ndarray) -> np.ndarray:
        if self.background_method == "edge_adaptive":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._ref_gray is None:
                self._reset_ref(gray)
                return np.zeros_like(gray)

            ref_mean = float(np.mean(self._ref_gray))
            cur_mean = float(np.mean(gray))
            if abs(cur_mean - ref_mean) > 18.0:
                self._reset_ref(gray)
                return np.zeros_like(gray)

            scale = (ref_mean + 1.0) / (cur_mean + 1.0)
            norm_gray = np.clip(gray.astype(np.float32) * scale, 0, 255).astype(np.uint8)

            diff = cv2.absdiff(self._ref_gray, norm_gray)
            diff_edges = cv2.Canny(diff, self.canny_low, self.canny_high)
            cur_edges = cv2.Canny(norm_gray, 15, 50)
            novel_edges = cv2.bitwise_and(cur_edges, cv2.bitwise_not(self._ref_edges))
            combined = cv2.bitwise_and(diff_edges, cv2.dilate(novel_edges, np.ones((3, 3), np.uint8)))
            mask = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=5)

            if float(np.count_nonzero(mask)) / mask.size > 0.35:
                if self.tile_reset:
                    h_g, w_g = gray.shape
                    cur_ref_edges = cv2.dilate(cv2.Canny(gray, 60, 150), np.ones((3, 3), np.uint8))
                    grid = 8
                    for r in range(grid):
                        y0, y1 = (r * h_g) // grid, ((r + 1) * h_g) // grid
                        for c_idx in range(grid):
                            x0, x1 = (c_idx * w_g) // grid, ((c_idx + 1) * w_g) // grid
                            tile = mask[y0:y1, x0:x1]
                            if tile.size > 0 and float(np.count_nonzero(tile)) / tile.size > 0.50:
                                self._ref_gray[y0:y1, x0:x1] = gray[y0:y1, x0:x1]
                                self._ref_edges[y0:y1, x0:x1] = cur_ref_edges[y0:y1, x0:x1]
                else:
                    self._reset_ref(gray)
                return np.zeros_like(gray)
            return mask

        if self.background_method == "first_frame":
            if self._first_frame is None:
                self._first_frame = frame.copy()
            frame_diff = cv2.absdiff(self._first_frame, frame)
            edged = cv2.Canny(frame_diff, self.canny_low, self.canny_high)
            kernel = np.ones((5, 5), np.uint8)
            return cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=5)

        raw_mask = self._bg_sub.apply(frame, learningRate=self.mog2_learning_rate)
        if self.detect_shadows:
            _, mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)
        else:
            mask = raw_mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=5)
        return mask

    def _detect_luggage_boxes(self, img: np.ndarray) -> List[List[int]]:
        if self._luggage_net is None or img.size == 0:
            return []
        res = self._luggage_net.predict(
            img, device="cpu", imgsz=640, conf=self.luggage_conf, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        return [[int(v) for v in b] for b in res.boxes.xyxy.cpu().numpy()]

    def _is_confirmed_luggage(self, work: np.ndarray, dim: List[int], native_frame: np.ndarray, inv_s1: float) -> bool:
        if self._luggage_net is None:
            return True
        if self.luggage_mode in ("full", "either"):
            if self._luggage_cache_frame != self.frame_no:
                self._luggage_cache_boxes = self._detect_luggage_boxes(work)
                self._luggage_cache_frame = self.frame_no
            cx = (dim[0] + dim[2]) / 2.0
            cy = (dim[1] + dim[3]) / 2.0
            for lbox in self._luggage_cache_boxes:
                inside = (lbox[0] <= cx <= lbox[2]) and (lbox[1] <= cy <= lbox[3])
                if inside or iou(dim, lbox) > 0.05 or containment(dim, lbox) > 0.30 or containment(lbox, dim) > 0.30:
                    return True
            if self.luggage_mode == "full":
                return False
        oh, ow = native_frame.shape[:2]
        nx1, ny1 = int(round(dim[0] * inv_s1)), int(round(dim[1] * inv_s1))
        nx2, ny2 = int(round(dim[2] * inv_s1)), int(round(dim[3] * inv_s1))
        pad_x = max(45, int(round((nx2 - nx1) * 0.75)))
        pad_y = max(45, int(round((ny2 - ny1) * 0.75)))
        ctx_crop = native_frame[
            max(0, ny1 - pad_y):min(oh, ny2 + pad_y),
            max(0, nx1 - pad_x):min(ow, nx2 + pad_x),
        ]
        return len(self._detect_luggage_boxes(ctx_crop)) > 0

    def _detect_yolov8_persons(self, img: np.ndarray) -> List[List[int]]:
        if img.size == 0:
            return []
        res = self._yolov8.predict(
            img, device="cpu", imgsz=self.yolov8_imgsz,
            conf=self.min_confidence, classes=[0], verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        return [[int(v) for v in b] for b in res.boxes.xyxy.cpu().numpy()]

    def _is_mobilenet_person(self, crop: np.ndarray) -> bool:
        if crop.size == 0:
            return False
        if self.verifier == "yolov8n":
            return len(self._detect_yolov8_persons(crop)) > 0
        blob = cv2.dnn.blobFromImage(cv2.resize(crop, (300, 300)), 0.007843, (300, 300), 127.5)
        self.mobilenet.setInput(blob)
        dets = self.mobilenet.forward()
        for i in range(dets.shape[2]):
            if float(dets[0, 0, i, 2]) > self.min_confidence:
                if self.MOBILENET_CLASSES[int(dets[0, 0, i, 1])] == "person":
                    return True
        return False

    def _detect_yolo_persons(self, img: np.ndarray) -> List[List[int]]:
        if self.verifier == "yolov8n":
            return self._detect_yolov8_persons(img)
        boxes, idxs, class_ids, _ = self.yolo.detect(img)
        persons: List[List[int]] = []
        if idxs is not None and len(idxs) > 0:
            for i in idxs.flatten():
                if self.yolo_labels[class_ids[i]] == "person":
                    x, y, w, h = boxes[i]
                    persons.append([x, y, x + w, y + h])
        return persons

    def _is_covered_by_yolo_person(self, frame: np.ndarray, dim: List[int]) -> bool:
        if self._yolo_cache_frame != self.frame_no:
            self._yolo_cache_persons = self._detect_yolo_persons(frame)
            self._yolo_cache_frame = self.frame_no
        for pbox in self._yolo_cache_persons:
            if containment(dim, pbox) > 0.40 or iou(dim, pbox) > 0.25:
                return True
        return False

    def _has_nearby_person(self, frame: np.ndarray, dim: List[int]) -> bool:
        if self._yolo_cache_frame != self.frame_no:
            self._yolo_cache_persons = self._detect_yolo_persons(frame)
            self._yolo_cache_frame = self.frame_no
        for pbox in self._yolo_cache_persons:
            pw = max(1, pbox[2] - pbox[0])
            gap_x = max(0, max(dim[0] - pbox[2], pbox[0] - dim[2]))
            gap_y = max(0, max(dim[1] - pbox[3], pbox[1] - dim[3]))
            if (gap_x * gap_x + gap_y * gap_y) ** 0.5 <= 0.5 * pw:
                return True
        return False

    def _find_owner(self, obj: TrackedObject) -> Optional[List[int]]:
        dim = obj.dim
        first_seen = obj.frames[0]
        by_frame = {fn: raw for fn, raw, _ in self._history}
        if not by_frame:
            return None

        all_keys = sorted(by_frame.keys())
        probe_frames = []
        for target in (first_seen - 30, first_seen - 15, first_seen, first_seen + 15):
            nearest = min(all_keys, key=lambda k: abs(k - target))
            if nearest not in probe_frames and abs(nearest - target) <= 40:
                probe_frames.append(nearest)

        cx = (dim[0] + dim[2]) / 2.0
        cy = (dim[1] + dim[3]) / 2.0
        pad = 45
        padded = [dim[0] - pad, dim[1] - pad, dim[2] + pad, dim[3] + pad]
        max_dist = max(dim[2] - dim[0], dim[3] - dim[1]) * 1.8 + 90.0

        best_score, best_person = 0.0, None
        for fn in probe_frames:
            for pbox in self._detect_yolo_persons(by_frame[fn]):
                ov = iou(pbox, padded)
                px = (pbox[0] + pbox[2]) / 2.0
                py = (pbox[1] + pbox[3]) / 2.0
                dist = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
                if ov > 0.0:
                    score = 1.0 + ov
                elif dist <= max_dist:
                    score = 1.0 - (dist / max_dist)
                else:
                    continue
                if score > best_score:
                    best_score, best_person = score, pbox
        return best_person

    def _save_alert_snapshot(self, frame: np.ndarray, obj: TrackedObject):
        os.makedirs(self.alerts_dir, exist_ok=True)
        x1, y1, x2, y2 = obj.dim
        annotated = frame.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        if obj.owner_box:
            ox1, oy1, ox2, oy2 = obj.owner_box
            cv2.rectangle(annotated, (ox1, oy1), (ox2, oy2), (0, 255, 0), 2)
        fname = f"{self.camera_id}_obj{obj.idx}_frame{self.frame_no}.jpg"
        cv2.imwrite(os.path.join(self.alerts_dir, fname), annotated)

    def process(self, frame: np.ndarray) -> dict:
        self.frame_no += 1
        new_events: List[dict] = []
        annotated = frame.copy()

        orig_h, orig_w = frame.shape[:2]
        if self.max_stage1_width > 0 and orig_w > 720:
            s1_scale = self.max_stage1_width / float(orig_w)
            work = cv2.resize(frame, (self.max_stage1_width, int(round(orig_h * s1_scale))), interpolation=cv2.INTER_AREA)
        else:
            s1_scale = 1.0
            work = frame
        inv_s1 = 1.0 / s1_scale

        motion_map = self._segment(work)
        if self.frame_no % self.history_stride == 0 or self.frame_no == 1:
            self._history.append((self.frame_no, work.copy(), motion_map))

        if self.frame_no <= self.warmup_frames:
            return {
                "camera_id": self.camera_id,
                "frame_no": self.frame_no,
                "annotated": annotated,
                "new_events": new_events,
            }

        contours, _ = cv2.findContours(motion_map.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        abandoned_objs = [o for o in self.tracked_objects if o.is_abandoned]

        wh, ww = work.shape[:2]
        if self.relative_area:
            scale = (wh * ww) / (640.0 * 480.0)
            min_area = max(40, int(round(self.min_contour_area * scale)))
            max_area = int(round(self.max_contour_area * scale))
        else:
            min_area, max_area = self.min_contour_area, self.max_contour_area

        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if (w * h) > max_area or w > int(ww * 0.40) or h > int(wh * 0.45):
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            dim = [x, y, x + w, y + h]
            if x <= 3 or dim[2] >= ww - 3 or y <= 3 or dim[3] >= wh - 3:
                continue

            if any(
                iou(dim, ao.dim) > 0.15 or ((cx - ao.center[0]) ** 2 + (cy - ao.center[1]) ** 2) ** 0.5 < 45.0
                for ao in abandoned_objs
            ):
                continue

            matched = None
            best_score = self.iou_match_thresh
            for obj in self.tracked_objects:
                if obj.is_abandoned:
                    continue
                score = iou(dim, obj.dim)
                if score > best_score:
                    best_score, matched = score, obj

            if matched is None and self.centroid_assoc:
                best_dist = 20.0
                for obj in self.tracked_objects:
                    if obj.is_abandoned or obj.last_frame >= self.frame_no:
                        continue
                    d_c = ((cx - obj.center[0]) ** 2 + (cy - obj.center[1]) ** 2) ** 0.5
                    if d_c <= best_dist and (
                        iou(dim, obj.dim) > 0.10
                        or containment(dim, obj.dim) > 0.50
                        or containment(obj.dim, dim) > 0.50
                    ):
                        best_dist, matched = d_c, obj

            if matched is None:
                matched = TrackedObject(self._next_idx, (cx, cy), dim, drift_lock_delay=self.drift_lock_delay)
                matched.frames.append(self.frame_no)
                self._next_idx += 1
                self.tracked_objects.append(matched)
            else:
                matched.update(self.frame_no, dim, (cx, cy))

            still_static = (
                matched.static_count > self.static_frame_threshold
                and matched.drift <= self.max_center_drift
            )
            due_for_check = (self.frame_no - matched._last_classify_frame) >= self.reclassify_interval

            if still_static and not matched.is_abandoned and due_for_check:
                matched._last_classify_frame = self.frame_no
                pad = int(round(25 * inv_s1))
                nx1, ny1 = int(round(x * inv_s1)), int(round(y * inv_s1))
                nx2, ny2 = int(round((x + w) * inv_s1)), int(round((y + h) * inv_s1))
                crop = frame[
                    max(0, ny1 - pad):min(orig_h, ny2 + pad),
                    max(0, nx1 - pad):min(orig_w, nx2 + pad),
                ]
                person_vetoes, clean_streak = self._votes.get(matched.idx, [0, 0])
                is_person = self._is_mobilenet_person(crop) or self._is_covered_by_yolo_person(work, dim)
                if is_person:
                    person_vetoes += 1
                    clean_streak = 0
                elif self.owner_proximity and self._has_nearby_person(work, dim):
                    clean_streak = 0
                else:
                    clean_streak += 1
                self._votes[matched.idx] = [person_vetoes, clean_streak]

                if clean_streak >= 2 and person_vetoes <= 2:
                    if not self._is_confirmed_luggage(work, dim, frame, inv_s1):
                        continue
                    matched.is_abandoned = True
                    matched.owner_box = self._find_owner(matched)
                    abandoned_objs.append(matched)
                    out_dim = [int(round(v * inv_s1)) for v in dim] if s1_scale != 1.0 else dim
                    out_loc = (int(round(cx * inv_s1)), int(round(cy * inv_s1))) if s1_scale != 1.0 else (cx, cy)
                    out_own = (
                        [int(round(v * inv_s1)) for v in matched.owner_box]
                        if (matched.owner_box is not None and s1_scale != 1.0)
                        else matched.owner_box
                    )
                    event = {
                        "camera_id": self.camera_id,
                        "object_id": matched.idx,
                        "frame_no": self.frame_no,
                        "location": out_loc,
                        "bbox": out_dim,
                        "owner_bbox": out_own,
                        "timestamp": time.time(),
                    }
                    new_events.append(event)
                    self.events.append(event)

        self.tracked_objects = [
            o for o in self.tracked_objects
            if (self.frame_no - o.last_frame <= self.stale_after) or o.is_abandoned
        ]
        for o in self.tracked_objects:
            if o.is_abandoned:
                x1, y1, x2, y2 = [int(round(v * inv_s1)) for v in o.dim] if s1_scale != 1.0 else o.dim
                ocx = int(round(o.center[0] * inv_s1)) if s1_scale != 1.0 else o.center[0]
                ocy = int(round(o.center[1] * inv_s1)) if s1_scale != 1.0 else o.center[1]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(
                    annotated, "ABANDONED OBJECT", (ocx, max(20, ocy - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
                )

        return {
            "camera_id": self.camera_id,
            "frame_no": self.frame_no,
            "annotated": annotated,
            "new_events": new_events,
        }