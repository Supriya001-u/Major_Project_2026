"""
Accuracy Evaluation Module (Detection & Tracking)
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Evaluates predicted vehicle detections and DeepSORT tracks against
user-supplied ground-truth annotations.

Important Integrity Rule:
  Never fabricates ground-truth annotations or accuracy metrics.
  When ground-truth data is unavailable, returns:
    "Not evaluated: ground-truth annotations unavailable"
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional, Tuple


ANNOTATION_INSTRUCTIONS = """
Ground-Truth Annotation Format (JSON):
{
  "frames": {
    "0": [
      {"bbox": [x1, y1, x2, y2], "class_name": "car", "track_id": 1}
    ],
    "1": [
      {"bbox": [x1, y1, x2, y2], "class_name": "car", "track_id": 1}
    ]
  }
}

Or CSV with header:
frame,x1,y1,x2,y2,class_name,track_id
0,100,200,220,310,car,1
""".strip()


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute Intersection-over-Union (IoU) for two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def parse_ground_truth_json(raw_text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse ground-truth JSON string into frame_id -> list of annotation dicts."""
    payload = json.loads(raw_text)
    frames = payload.get("frames", payload) if isinstance(payload, dict) else {}
    parsed: Dict[str, List[Dict[str, Any]]] = {}
    for fid, items in frames.items():
        if isinstance(items, list):
            parsed[str(fid)] = [
                {
                    "bbox": [float(v) for v in it["bbox"]],
                    "class_name": str(it.get("class_name", "vehicle")).lower(),
                    "track_id": it.get("track_id"),
                }
                for it in items
                if "bbox" in it and len(it["bbox"]) == 4
            ]
    return parsed


def parse_ground_truth_csv(raw_text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse ground-truth CSV string into frame_id -> list of annotation dicts."""
    reader = csv.DictReader(io.StringIO(raw_text))
    parsed: Dict[str, List[Dict[str, Any]]] = {}
    for row in reader:
        fid = str(row.get("frame", "")).strip()
        if not fid:
            continue
        bbox = [
            float(row["x1"]),
            float(row["y1"]),
            float(row["x2"]),
            float(row["y2"]),
        ]
        tid_raw = row.get("track_id", "")
        tid = int(tid_raw) if str(tid_raw).strip().isdigit() else (str(tid_raw).strip() or None)
        parsed.setdefault(fid, []).append({
            "bbox": bbox,
            "class_name": str(row.get("class_name", "vehicle")).strip().lower(),
            "track_id": tid,
        })
    return parsed


def _compute_ap(recalls: List[float], precisions: List[float]) -> float:
    """Compute 11-point / all-point interpolated Average Precision."""
    if not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def evaluate_detections(
    predictions_by_frame: Dict[str, List[Dict[str, Any]]],
    ground_truth_by_frame: Optional[Dict[str, List[Dict[str, Any]]]],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluate predicted bounding boxes against labelled ground truth.

    Returns Precision, Recall, F1-score, per-class AP, and mAP@iou_threshold.
    """
    if not ground_truth_by_frame:
        return {
            "evaluated": False,
            "status": "Not evaluated: ground-truth annotations unavailable",
            "iou_threshold": iou_threshold,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "mAP": None,
            "per_class_ap": {},
        }

    all_frames = sorted(set(ground_truth_by_frame.keys()) | set(predictions_by_frame.keys()))
    classes = set()
    for fid in all_frames:
        for gt in ground_truth_by_frame.get(fid, []):
            classes.add(str(gt.get("class_name", "vehicle")).lower())
        for pr in predictions_by_frame.get(fid, []):
            classes.add(str(pr.get("class_name", "vehicle")).lower())

    total_tp = 0
    total_fp = 0
    total_fn = 0
    per_class_ap: Dict[str, float] = {}

    for cls_name in sorted(classes):
        cls_preds = []
        cls_gt_count = 0
        gt_matched: Dict[str, List[bool]] = {}

        for fid in all_frames:
            gts = [
                g for g in ground_truth_by_frame.get(fid, [])
                if str(g.get("class_name", "vehicle")).lower() == cls_name
            ]
            gt_matched[fid] = [False] * len(gts)
            cls_gt_count += len(gts)

            for p in predictions_by_frame.get(fid, []):
                if str(p.get("class_name", "vehicle")).lower() == cls_name:
                    cls_preds.append((fid, float(p.get("confidence", 1.0)), p["bbox"]))

        # Sort predictions by descending confidence
        cls_preds.sort(key=lambda x: x[1], reverse=True)

        tp_list = []
        fp_list = []
        for fid, _conf, p_box in cls_preds:
            gts = [
                g for g in ground_truth_by_frame.get(fid, [])
                if str(g.get("class_name", "vehicle")).lower() == cls_name
            ]
            best_iou = 0.0
            best_idx = -1
            for idx, g in enumerate(gts):
                if gt_matched[fid][idx]:
                    continue
                iou = compute_iou(p_box, g["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= iou_threshold and best_idx >= 0:
                gt_matched[fid][best_idx] = True
                tp_list.append(1)
                fp_list.append(0)
            else:
                tp_list.append(0)
                fp_list.append(1)

        tp_sum = sum(tp_list)
        fp_sum = sum(fp_list)
        fn_sum = max(0, cls_gt_count - tp_sum)
        total_tp += tp_sum
        total_fp += fp_sum
        total_fn += fn_sum

        if cls_gt_count > 0:
            cum_tp = 0
            cum_fp = 0
            recalls, precisions = [], []
            for t, f in zip(tp_list, fp_list):
                cum_tp += t
                cum_fp += f
                recalls.append(cum_tp / cls_gt_count)
                precisions.append(cum_tp / max(1, cum_tp + cum_fp))
            per_class_ap[cls_name] = round(_compute_ap(recalls, precisions), 4)

    precision = total_tp / max(1, total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / max(1, total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map_val = (sum(per_class_ap.values()) / len(per_class_ap)) if per_class_ap else 0.0

    return {
        "evaluated": True,
        "status": "Evaluated",
        "iou_threshold": iou_threshold,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mAP": round(map_val, 4),
        "per_class_ap": per_class_ap,
    }


def evaluate_tracking(
    tracks_by_frame: Dict[str, List[Dict[str, Any]]],
    ground_truth_by_frame: Optional[Dict[str, List[Dict[str, Any]]]],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluate multi-object tracking against ground-truth track IDs.
    Computes TP, FP, FN, ID switches, and MOTA.
    """
    if not ground_truth_by_frame:
        return {
            "evaluated": False,
            "status": "Not evaluated: ground-truth annotations unavailable",
            "mota": None,
            "id_switches": None,
        }

    # Check if ground truth actually contains track_id labels
    has_gt_ids = any(
        gt.get("track_id") is not None
        for items in ground_truth_by_frame.values()
        for gt in items
    )
    if not has_gt_ids:
        return {
            "evaluated": False,
            "status": "Not evaluated: ground-truth track_id labels unavailable",
            "mota": None,
            "id_switches": None,
        }

    # Sort numeric frame keys naturally where possible
    def _sort_key(k: str):
        return (0, int(k)) if k.isdigit() else (1, k)

    all_frames = sorted(set(ground_truth_by_frame.keys()) | set(tracks_by_frame.keys()), key=_sort_key)

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    last_gt_to_pred: Dict[Any, Any] = {}

    for fid in all_frames:
        gts = [g for g in ground_truth_by_frame.get(fid, []) if g.get("track_id") is not None]
        prs = tracks_by_frame.get(fid, [])
        total_gt += len(gts)

        used_pr = set()
        matched_gt = set()

        # Greedy best-IoU matching
        pairs = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(prs):
                iou = compute_iou(g["bbox"], p["bbox"])
                if iou >= iou_threshold:
                    pairs.append((iou, gi, pi))
        pairs.sort(reverse=True)

        for _iou, gi, pi in pairs:
            if gi in matched_gt or pi in used_pr:
                continue
            matched_gt.add(gi)
            used_pr.add(pi)
            total_tp += 1

            gt_id = gts[gi]["track_id"]
            pr_id = prs[pi].get("track_id")
            if gt_id in last_gt_to_pred and last_gt_to_pred[gt_id] != pr_id:
                id_switches += 1
            last_gt_to_pred[gt_id] = pr_id

        total_fn += len(gts) - len(matched_gt)
        total_fp += len(prs) - len(used_pr)

    mota = (1.0 - (total_fp + total_fn + id_switches) / total_gt) if total_gt > 0 else 0.0
    return {
        "evaluated": True,
        "status": "Evaluated",
        "total_gt_objects": total_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "id_switches": id_switches,
        "mota": round(mota, 4),
    }


def export_evaluation_csv(det_report: Dict[str, Any], trk_report: Dict[str, Any]) -> str:
    """Export detection and tracking evaluation reports as CSV."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Section", "Metric", "Value"])
    for k, v in det_report.items():
        w.writerow(["Detection", k, json.dumps(v) if isinstance(v, dict) else v])
    for k, v in trk_report.items():
        w.writerow(["Tracking", k, json.dumps(v) if isinstance(v, dict) else v])
    return buf.getvalue()


def export_evaluation_json(det_report: Dict[str, Any], trk_report: Dict[str, Any]) -> str:
    """Export detection and tracking evaluation reports as JSON."""
    return json.dumps({"detection": det_report, "tracking": trk_report}, indent=2, default=str)
