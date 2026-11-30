"""
Traffic Video Processing Pipeline
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Processes the ENTIRE recorded video from first frame to last frame.
No hardcoded duration limits.
"""

import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2

from src.tracking.tracker import VehicleTracker
from src.traffic_analysis.vehicle_counter import VehicleCounter
from src.emergency_detection.emergency import EmergencyVehicleDetector


# ── Output resolution for annotated video ─────────────────────────────────────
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
) -> Dict:
    """
    Process a recorded traffic video from first frame to last frame.

    Parameters
    ----------
    video_path : str or Path
        Path to the input traffic video.
    detector : VehicleDetector
        Initialised YOLO detector (must be ready).
    output_path : str or Path, optional
        Path for the annotated output video. Defaults to results/dashboard_traffic_analysis.mp4.
    frame_skip : int
        Process every Nth source frame (1 = every frame, 2 = every other frame, …).
        Higher values increase speed at the cost of temporal resolution.
    yolo_imgsz : int
        YOLO inference image size (e.g. 320, 416, 640). Smaller = faster on CPU.
    progress_callback : callable, optional
        Called after each processed frame with (frames_done, total_frames, elapsed_s, proc_fps).
    cancel_flag : callable, optional
        Called each iteration; returns True to request early stop.

    Returns
    -------
    dict with keys:
        output_path, frames_processed, total_source_frames, detections,
        regions (per-region stats), source_fps, proc_fps,
        source_resolution, duration_seconds, emergency_lane, emergency_confidence,
        cancelled (bool), processing_time_s
    """
    root = Path(__file__).resolve().parents[2]

    if output_path is None:
        output_path = root / "results" / "dashboard_traffic_analysis.mp4"
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Validate detector ──────────────────────────────────────────────────────
    if not detector.is_ready()[0]:
        raise RuntimeError(detector.is_ready()[1])

    # ── Open video ─────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 25.0

    original_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s      = total_frames / source_fps if source_fps > 0 else 0.0

    if total_frames <= 0:
        # Cannot determine total — will process until cap is exhausted
        total_frames = None

    # ── Initialise pipeline components ────────────────────────────────────────
    tracker  = VehicleTracker()
    counter  = VehicleCounter()
    emerg    = EmergencyVehicleDetector()

    if not tracker.is_ready()[0]:
        raise RuntimeError(tracker.is_ready()[1])

    # ── Set up output video writer ────────────────────────────────────────────
    effective_fps = max(1.0, source_fps / max(1, frame_skip))
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        effective_fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated output video writer.")

    # ── Per-region statistics accumulator ─────────────────────────────────────
    stats: Dict[str, Dict] = {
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

    # ── Processing loop ───────────────────────────────────────────────────────
    source_frame_number = 0   # counts every source frame read
    processed_frames    = 0   # counts frames actually sent to YOLO
    total_detections    = 0
    emergency_lane      = None
    emergency_confidence= 0.0
    cancelled           = False
    start_time          = time.time()

    try:
        while True:
            # Check for user-requested cancellation
            if cancel_flag is not None and cancel_flag():
                cancelled = True
                break

            success, frame = cap.read()
            if not success:
                break  # Natural end of video

            source_frame_number += 1

            # Skip frames for speed (process every Nth frame)
            if (source_frame_number - 1) % max(1, frame_skip) != 0:
                continue

            # ── YOLO detection ───────────────────────────────────────────────
            try:
                detections = detector.detect_frame(frame, imgsz=yolo_imgsz)
            except TypeError:
                detections = detector.detect_frame(frame)
            total_detections += len(detections)

            # ── DeepSORT tracking ────────────────────────────────────────────
            tracks = tracker.update_tracks(detections, frame)

            # ── ROI counting + density ───────────────────────────────────────
            results = counter.update(tracks, frame_size=(frame.shape[1], frame.shape[0]))

            # ── Emergency detection (rule-based) ─────────────────────────────
            lane_assignment = {}
            for idx, track in enumerate(tracks):
                x1, y1, x2, y2 = track["bbox"]
                cx = (x1 + x2) / 2
                lane_assignment[idx] = "Region A" if cx < frame.shape[1] / 2 else "Region B"

            em_dets = [
                {
                    "bbox": t["bbox"],
                    "confidence": 1.0 if any(
                        kw in t["class_name"].lower()
                        for kw in ("emergency", "ambulance", "fire")
                    ) else 0.0,
                    "class_name": t["class_name"],
                }
                for t in tracks
            ]
            is_em, em_lane, em_conf = emerg.check_emergency(em_dets, lane_assignment)
            if is_em and em_lane:
                emergency_lane = em_lane
                emergency_confidence = em_conf

            # ── Accumulate per-region statistics ─────────────────────────────
            for name, data in results.items():
                current  = data["current_vehicles"]
                density  = data["density"]
                cong     = data["congestion"]

                stats[name]["peak_vehicles"] = max(stats[name]["peak_vehicles"], current)
                if current > 0:
                    stats[name]["frames_with_vehicles"] += 1
                stats[name]["density_sum"] += density
                stats[name]["peak_density"] = max(stats[name]["peak_density"], density)
                if congestion_rank.get(cong, 0) > congestion_rank.get(stats[name]["peak_congestion"], 0):
                    stats[name]["peak_congestion"] = cong

            # ── Draw annotations ──────────────────────────────────────────────
            _annotate_frame(frame, tracks, results, counter.rois)

            resized = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
            writer.write(resized)
            processed_frames += 1

            # ── Report progress ───────────────────────────────────────────────
            if progress_callback is not None:
                elapsed = time.time() - start_time
                proc_fps_now = processed_frames / elapsed if elapsed > 0 else 0.0
                progress_callback(source_frame_number, total_frames or source_frame_number, elapsed, proc_fps_now)

    finally:
        cap.release()
        writer.release()

    if processed_frames == 0:
        raise RuntimeError("No frames could be processed from the video.")

    # ── Finalise stats ────────────────────────────────────────────────────────
    for name in stats:
        stats[name]["average_density"] = (
            stats[name]["density_sum"] / processed_frames
        )
        stats[name]["unique_tracker_ids"] = len(counter.counted_ids[name])
        del stats[name]["density_sum"]

    total_elapsed = time.time() - start_time
    proc_fps = processed_frames / total_elapsed if total_elapsed > 0 else 0.0

    return {
        "output_path": str(output_path),
        "frames_processed": processed_frames,
        "total_source_frames": source_frame_number,
        "total_video_frames": total_frames,
        "detections": total_detections,
        "regions": stats,
        "source_fps": source_fps,
        "proc_fps": round(proc_fps, 2),
        "source_resolution": (original_width, original_height),
        "duration_seconds": round(duration_s, 2),
        "emergency_lane": emergency_lane,
        "emergency_confidence": emergency_confidence,
        "cancelled": cancelled,
        "processing_time_s": round(total_elapsed, 2),
    }


def _annotate_frame(frame, tracks, region_results, rois) -> None:
    """Draw bounding boxes, track IDs and region statistics onto a frame in-place."""
    h, w = frame.shape[:2]

    # Draw ROI boundaries
    for name, (x1, y1, x2, y2) in rois.items():
        sx1 = int(round(x1 * w / 1920.0))
        sy1 = int(round(y1 * h / 1080.0))
        sx2 = int(round(x2 * w / 1920.0))
        sy2 = int(round(y2 * h / 1080.0))
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 200, 0), 2)
        cv2.putText(frame, name, (sx1 + 6, max(28, sy1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

    # Draw tracks
    for track in tracks:
        x1, y1, x2, y2 = track["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 80, 0), 2)
        label = f'{track["class_name"]} #{track["track_id"]}'
        cv2.putText(frame, label, (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 80, 0), 1)

    # Draw region stats panel
    panel_y = 32
    for name, data in region_results.items():
        txt = (
            f'{name}: {data["current_vehicles"]} veh | '
            f'density={data["density"]:.2f} | {data["congestion"]}'
        )
        cv2.putText(frame, txt, (20, panel_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 220), 2)
        panel_y += 30
