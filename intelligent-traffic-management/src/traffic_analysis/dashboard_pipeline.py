"""
Traffic Video Processing Pipeline
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Processes the ENTIRE recorded video from first frame to last frame.
No hardcoded duration limits.
Integrates:
  - YOLOv8 vehicle detection (plus optional custom emergency YOLO weights)
  - DeepSORT multi-object tracking
  - ROI vehicle counting & composite density
  - Virtual line crossing (directional + class-wise)
  - Optional calibrated speed estimation (km/h)
  - Per-frame TReS temporal reliability engine
"""

import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2

from src.tracking.tracker import VehicleTracker
from src.traffic_analysis.vehicle_counter import VehicleCounter
from src.traffic_analysis.line_crossing import VirtualLineCounter
from src.traffic_analysis.speed_estimator import CalibrationConfig, SpeedEstimator
from src.traffic_analysis.tres_engine import RegionObservation, TReSEngine
from src.emergency_detection.emergency import EmergencyVehicleDetector


OUTPUT_WIDTH = 960
OUTPUT_HEIGHT = 540


def process_traffic_video(
    video_path,
    detector,
    output_path=None,
    frame_skip: int = 2,
    yolo_imgsz: int = 640,
    progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    counting_lines: Optional[Dict[str, Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
    speed_calibration: Optional[CalibrationConfig] = None,
    emergency_detector: Optional[EmergencyVehicleDetector] = None,
) -> Dict[str, Any]:
    """
    Process a recorded traffic video from first frame to last frame.
    """
    root = Path(__file__).resolve().parents[2]

    if output_path is None:
        output_path = root / "results" / "dashboard_traffic_analysis.mp4"
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not detector.is_ready()[0]:
        raise RuntimeError(detector.is_ready()[1])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 25.0

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / source_fps if source_fps > 0 else 0.0
    if total_frames <= 0:
        total_frames = None

    tracker = VehicleTracker()
    if not tracker.is_ready()[0]:
        cap.release()
        raise RuntimeError(tracker.is_ready()[1])

    counter = VehicleCounter()
    line_counter = VirtualLineCounter(lines=counting_lines)
    speed_estimator = SpeedEstimator(fps=source_fps, calibration=speed_calibration)
    emerg = emergency_detector or EmergencyVehicleDetector()
    tres_engine = TReSEngine(region_names=list(counter.rois.keys()))

    effective_fps = max(1.0, source_fps / max(1, frame_skip))
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        effective_fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )
    if not writer.is_opened() if hasattr(writer, "is_opened") else not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated output video writer.")

    stats: Dict[str, Dict[str, Any]] = {
        name: {
            "peak_vehicles": 0,
            "frames_with_vehicles": 0,
            "density_sum": 0.0,
            "peak_density": 0.0,
            "peak_congestion": "LOW",
        }
        for name in counter.rois
    }
    congestion_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}

    source_frame_number = 0
    processed_frames = 0
    total_detections = 0
    emergency_lane = None
    emergency_confidence = 0.0
    cancelled = False
    start_time = time.time()

    predictions_by_frame: Dict[str, list] = {}
    tracks_by_frame: Dict[str, list] = {}

    try:
        while True:
            if cancel_flag is not None and cancel_flag():
                cancelled = True
                break

            success, frame = cap.read()
            if not success:
                break

            source_frame_number += 1
            if (source_frame_number - 1) % max(1, frame_skip) != 0:
                continue

            # 1. Vehicle detection
            try:
                detections = detector.detect_frame(frame, imgsz=yolo_imgsz)
            except TypeError:
                detections = detector.detect_frame(frame)
            total_detections += len(detections)

            # Optional custom emergency YOLO inference
            custom_em_dets = emerg.detect_emergency_in_frame(frame, imgsz=yolo_imgsz)
            all_em_candidates = detections + custom_em_dets

            # 2. DeepSORT tracking
            tracks = tracker.update_tracks(detections, frame)

            # Store compact predictions/tracks for optional ground-truth evaluation
            fkey = str(source_frame_number - 1)
            predictions_by_frame[fkey] = [
                {"bbox": d["bbox"], "confidence": d["confidence"], "class_name": d["class_name"]}
                for d in detections
            ]
            tracks_by_frame[fkey] = [
                {"track_id": t["track_id"], "bbox": t["bbox"], "class_name": t["class_name"]}
                for t in tracks
            ]

            # 3. ROI counting & density
            frame_sz = (frame.shape[1], frame.shape[0])
            results = counter.update(tracks, frame_size=frame_sz)

            # 4. Virtual line crossing
            line_counter.update(tracks, frame_size=frame_sz)

            # 5. Optional calibrated speed estimation
            track_speeds = speed_estimator.update(tracks, frame_index=source_frame_number)

            # 6. Emergency vehicle check (custom model + rule-based fallback)
            em_lane_map = {}
            for idx, det in enumerate(all_em_candidates):
                bx1, _by1, bx2, _by2 = det["bbox"]
                cx = (bx1 + bx2) / 2.0
                em_lane_map[idx] = "Region A" if cx < frame.shape[1] / 2.0 else "Region B"

            is_em, em_lane, em_conf = emerg.check_emergency(all_em_candidates, em_lane_map)
            if is_em and em_lane:
                emergency_lane = em_lane
                emergency_confidence = max(emergency_confidence, em_conf)

            # 7. Feed real per-frame observations into TReS
            tres_obs = {
                name: RegionObservation(
                    density=data["density"],
                    vehicle_count=data["current_vehicles"],
                    track_count=data["current_vehicles"],
                )
                for name, data in results.items()
            }
            tres_engine.push_observations(tres_obs)

            # 8. Accumulate stats
            for name, data in results.items():
                current = data["current_vehicles"]
                density = data["density"]
                cong = data["congestion"]
                stats[name]["peak_vehicles"] = max(stats[name]["peak_vehicles"], current)
                if current > 0:
                    stats[name]["frames_with_vehicles"] += 1
                stats[name]["density_sum"] += density
                stats[name]["peak_density"] = max(stats[name]["peak_density"], density)
                if congestion_rank.get(cong, 0) > congestion_rank.get(stats[name]["peak_congestion"], 0):
                    stats[name]["peak_congestion"] = cong

            # 9. Annotate frame
            _annotate_frame(
                frame,
                tracks,
                results,
                counter.rois,
                counting_lines=line_counter.get_scaled_lines(frame_sz),
                track_speeds=track_speeds,
            )

            resized = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
            writer.write(resized)
            processed_frames += 1

            if progress_callback is not None:
                elapsed = time.time() - start_time
                proc_fps_now = processed_frames / elapsed if elapsed > 0 else 0.0
                progress_callback(source_frame_number, total_frames or source_frame_number, elapsed, proc_fps_now)

    finally:
        cap.release()
        writer.release()

    if processed_frames == 0:
        raise RuntimeError("No frames could be processed from the video.")

    for name in stats:
        stats[name]["average_density"] = stats[name]["density_sum"] / processed_frames
        stats[name]["unique_tracker_ids"] = len(counter.counted_ids[name])
        del stats[name]["density_sum"]

    total_elapsed = time.time() - start_time
    proc_fps = processed_frames / total_elapsed if total_elapsed > 0 else 0.0

    tres_rec = tres_engine.recommend(emergency_region=emergency_lane)

    return {
        "output_path": str(output_path),
        "frames_processed": processed_frames,
        "total_source_frames": source_frame_number,
        "total_video_frames": total_frames,
        "detections": total_detections,
        "regions": stats,
        "line_crossings": line_counter.get_summary(),
        "line_crossing_events": line_counter.events,
        "line_crossing_csv": line_counter.export_csv(),
        "line_crossing_json": line_counter.export_json(),
        "speed_summary": speed_estimator.get_summary(),
        "tres_recommendation": tres_rec,
        "source_fps": source_fps,
        "proc_fps": round(proc_fps, 2),
        "source_resolution": (original_width, original_height),
        "duration_seconds": round(duration_s, 2),
        "emergency_lane": emergency_lane,
        "emergency_confidence": emergency_confidence,
        "emergency_status": emerg.is_ready()[1],
        "emergency_custom_model_loaded": emerg.has_custom_model(),
        "predictions_by_frame": predictions_by_frame,
        "tracks_by_frame": tracks_by_frame,
        "cancelled": cancelled,
        "processing_time_s": round(total_elapsed, 2),
    }


def _annotate_frame(
    frame,
    tracks,
    region_results,
    rois,
    counting_lines=None,
    track_speeds=None,
) -> None:
    """Draw ROIs, counting lines, bounding boxes, track IDs, optional speeds, and region stats."""
    h, w = frame.shape[:2]

    for name, (x1, y1, x2, y2) in rois.items():
        sx1 = int(round(x1 * w / 1920.0))
        sy1 = int(round(y1 * h / 1080.0))
        sx2 = int(round(x2 * w / 1920.0))
        sy2 = int(round(y2 * h / 1080.0))
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 200, 0), 2)
        cv2.putText(frame, name, (sx1 + 6, max(28, sy1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

    if counting_lines:
        for name, (p1, p2) in counting_lines.items():
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            pt2 = (int(round(p2[0])), int(round(p2[1])))
            cv2.line(frame, pt1, pt2, (0, 215, 255), 3)
            cv2.putText(frame, f"{name} Line", (pt1[0] + 4, max(20, pt1[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)

    for track in tracks:
        x1, y1, x2, y2 = track["bbox"]
        tid = track["track_id"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 80, 0), 2)
        spd = track_speeds.get(tid) if track_speeds else None
        if spd is not None:
            label = f'{track["class_name"]} #{tid} {spd:.0f}km/h'
        else:
            label = f'{track["class_name"]} #{tid}'
        cv2.putText(frame, label, (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 80, 0), 1)

    panel_y = 32
    for name, data in region_results.items():
        txt = (
            f'{name}: {data["current_vehicles"]} veh | '
            f'density={data["density"]:.2f} | {data["congestion"]}'
        )
        cv2.putText(frame, txt, (20, panel_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 220), 2)
        panel_y += 30
