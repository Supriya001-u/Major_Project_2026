"""
Calibrated Vehicle Speed Estimation Module (Optional)
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Estimates vehicle speed in km/h from tracked centroid displacement over time
ONLY when explicit pixel-to-world calibration is provided.

Assumptions & Limitations:
  1. Planar road surface assumption: uses a uniform scalar meters-per-pixel factor
     derived from two user-supplied reference points and a known real-world distance.
  2. Perspective distortion is not corrected without full camera homography;
     accuracy degrades for vehicles far from the calibration plane.
  3. Requires accurate source video FPS and stable DeepSORT track IDs.
  4. Never presents raw pixel displacement as real-world speed when uncalibrated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.config import speed_config

Point = Tuple[float, float]


@dataclass
class CalibrationConfig:
    """Pixel-to-world calibration state."""
    point_a: Optional[Point] = None
    point_b: Optional[Point] = None
    real_distance_meters: Optional[float] = None
    meters_per_pixel: Optional[float] = None
    is_valid: bool = False
    status_message: str = "Speed estimation unavailable: camera calibration required."


def calibrate_from_points(
    point_a: Point,
    point_b: Point,
    real_distance_meters: float,
) -> CalibrationConfig:
    """
    Compute pixel-to-world scale from two pixel points and a known distance in meters.

    Rejects identical points or non-positive distances.
    """
    if real_distance_meters is None or real_distance_meters <= 0:
        return CalibrationConfig(
            point_a=point_a,
            point_b=point_b,
            real_distance_meters=real_distance_meters,
            is_valid=False,
            status_message="Invalid calibration: real-world distance must be positive (> 0 m).",
        )

    dx = float(point_b[0]) - float(point_a[0])
    dy = float(point_b[1]) - float(point_a[1])
    pixel_dist = math.hypot(dx, dy)

    if pixel_dist < 1e-3:
        return CalibrationConfig(
            point_a=point_a,
            point_b=point_b,
            real_distance_meters=real_distance_meters,
            is_valid=False,
            status_message="Invalid calibration: calibration points must be distinct (pixel distance > 0).",
        )

    mpp = float(real_distance_meters) / pixel_dist
    return CalibrationConfig(
        point_a=point_a,
        point_b=point_b,
        real_distance_meters=float(real_distance_meters),
        meters_per_pixel=mpp,
        is_valid=True,
        status_message=(
            f"Calibrated: {pixel_dist:.1f} px = {real_distance_meters:.2f} m "
            f"({mpp:.5f} m/px)."
        ),
    )


class SpeedEstimator:
    """
    Estimates smoothed vehicle speeds in km/h from DeepSORT tracks.
    Returns None / unavailable status whenever valid calibration is absent.
    """

    def __init__(
        self,
        fps: float = 25.0,
        calibration: Optional[CalibrationConfig] = None,
        min_kmh: Optional[float] = None,
        max_kmh: Optional[float] = None,
        smoothing_alpha: Optional[float] = None,
        min_frame_delta: Optional[int] = None,
    ):
        self.fps = float(fps) if fps and fps > 0 else 0.0
        self.calibration = calibration or CalibrationConfig()
        self.min_kmh = min_kmh if min_kmh is not None else speed_config.min_realistic_kmh
        self.max_kmh = max_kmh if max_kmh is not None else speed_config.max_realistic_kmh
        self.alpha = smoothing_alpha if smoothing_alpha is not None else speed_config.smoothing_alpha
        self.min_frame_delta = (
            min_frame_delta if min_frame_delta is not None else speed_config.min_frame_delta
        )

        # Per-track state
        self._last_pos: Dict[Any, Tuple[int, Point]] = {}
        self._smoothed_speed: Dict[Any, float] = {}
        self._speed_samples: Dict[Any, List[float]] = {}
        self._rejected_count: int = 0
        self._frame_index: int = 0

    def is_calibrated(self) -> Tuple[bool, str]:
        """Return whether valid calibration and valid FPS are available."""
        if not self.calibration.is_valid or self.calibration.meters_per_pixel is None:
            return False, self.calibration.status_message
        if self.fps <= 0:
            return False, "Speed estimation unavailable: invalid video FPS."
        return True, self.calibration.status_message

    def update(self, tracks: List[Dict[str, Any]], frame_index: Optional[int] = None) -> Dict[Any, Optional[float]]:
        """
        Update speed estimates for active tracks in the current frame.

        Args:
            tracks: List of track dicts with 'track_id' and 'bbox' ([x1,y1,x2,y2]).
            frame_index: Optional source frame index (for accurate dt when skipping frames).
                         If omitted, increments internal counter by 1.

        Returns:
            Mapping track_id -> smoothed speed in km/h (or None if uncalibrated/insufficient history).
        """
        if frame_index is not None:
            self._frame_index = int(frame_index)
        else:
            self._frame_index += 1

        ready, _ = self.is_calibrated()
        if not ready:
            return {t.get("track_id"): None for t in tracks if t.get("track_id") is not None}

        mpp = self.calibration.meters_per_pixel  # type: ignore[assignment]
        current_speeds: Dict[Any, Optional[float]] = {}

        for track in tracks:
            tid = track.get("track_id")
            bbox = track.get("bbox")
            if tid is None or not bbox or len(bbox) < 4:
                continue

            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            curr_pt: Point = (cx, cy)

            if tid in self._last_pos:
                prev_f, prev_pt = self._last_pos[tid]
                df = self._frame_index - prev_f
                if df >= self.min_frame_delta:
                    dt = df / self.fps
                    px_dist = math.hypot(curr_pt[0] - prev_pt[0], curr_pt[1] - prev_pt[1])
                    raw_kmh = ((px_dist * mpp) / dt) * 3.6  # type: ignore[operator]

                    if self.min_kmh <= raw_kmh <= self.max_kmh:
                        prev_s = self._smoothed_speed.get(tid)
                        if prev_s is None:
                            smoothed = raw_kmh
                        else:
                            smoothed = self.alpha * raw_kmh + (1.0 - self.alpha) * prev_s
                        self._smoothed_speed[tid] = smoothed
                        self._speed_samples.setdefault(tid, []).append(smoothed)
                        self._last_pos[tid] = (self._frame_index, curr_pt)
                    else:
                        # Reject unrealistic outlier without corrupting smoothed estimate
                        self._rejected_count += 1
                        self._last_pos[tid] = (self._frame_index, curr_pt)
            else:
                self._last_pos[tid] = (self._frame_index, curr_pt)

            current_speeds[tid] = (
                round(self._smoothed_speed[tid], 1) if tid in self._smoothed_speed else None
            )

        return current_speeds

    def get_summary(self) -> Dict[str, Any]:
        """Return aggregate speed statistics or clear unavailability status."""
        ready, msg = self.is_calibrated()
        if not ready:
            return {
                "available": False,
                "status_message": msg,
                "tracked_vehicles_with_speed": 0,
                "average_speed_kmh": None,
                "max_speed_kmh": None,
                "rejected_outliers": 0,
                "per_track_avg_kmh": {},
            }

        per_track = {
            str(tid): round(sum(vals) / len(vals), 1)
            for tid, vals in self._speed_samples.items()
            if vals
        }
        all_avgs = list(per_track.values())
        return {
            "available": True,
            "status_message": msg,
            "tracked_vehicles_with_speed": len(all_avgs),
            "average_speed_kmh": round(sum(all_avgs) / len(all_avgs), 1) if all_avgs else None,
            "max_speed_kmh": round(max(all_avgs), 1) if all_avgs else None,
            "rejected_outliers": self._rejected_count,
            "per_track_avg_kmh": per_track,
        }

    def reset(self) -> None:
        """Reset all per-track speed histories."""
        self._last_pos.clear()
        self._smoothed_speed.clear()
        self._speed_samples.clear()
        self._rejected_count = 0
        self._frame_index = 0
