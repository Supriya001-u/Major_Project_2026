"""
Virtual Line Crossing Counter Module
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Detects when tracked vehicles cross configurable virtual counting lines,
determines crossing direction via 2D cross-product orientation, prevents
duplicate counting using DeepSORT track IDs, and aggregates counts by
region, direction, and vehicle class.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional, Tuple

from src.config import line_crossing_config

Point = Tuple[float, float]
LineSegment = Tuple[Tuple[int, int], Tuple[int, int]]


def _ccw(a: Point, b: Point, c: Point) -> float:
    """2D cross product (b - a) x (c - a). Positive => counter-clockwise."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    """True if point p lies within bounding box of segment ab."""
    return (
        min(a[0], b[0]) - 1e-6 <= p[0] <= max(a[0], b[0]) + 1e-6
        and min(a[1], b[1]) - 1e-6 <= p[1] <= max(a[1], b[1]) + 1e-6
    )


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> Tuple[bool, str]:
    """
    Determine whether vehicle trajectory segment (p1 -> p2) crosses virtual line (q1 -> q2).

    Returns:
        (crossed: bool, direction: str)
        direction is 'inbound' when p1 is on the positive side of (q1 -> q2)
        and p2 is on the negative side, 'outbound' for the opposite, or 'none'.
    """
    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)

    # Proper crossing: p1 and p2 are on strictly opposite sides, and q1, q2 on opposite sides
    # In image coordinates (y downward), d1 < 0 corresponds to moving downward across a left-to-right line.
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        direction = "inbound" if d1 < 0 else "outbound"
        return True, direction

    # Collinear / endpoint touch fallback
    if abs(d1) < 1e-6 and abs(d2) > 1e-6 and _on_segment(q1, q2, p1):
        direction = "inbound" if d2 > 0 else "outbound"
        return True, direction
    if abs(d2) < 1e-6 and abs(d1) > 1e-6 and _on_segment(q1, q2, p2):
        direction = "inbound" if d1 < 0 else "outbound"
        return True, direction

    return False, "none"


class VirtualLineCounter:
    """
    Counts vehicles crossing configurable virtual lines per traffic region.

    Prevents duplicate counting using DeepSORT track IDs and handles
    temporarily lost or missing tracks safely.
    """

    def __init__(
        self,
        lines: Optional[Dict[str, LineSegment]] = None,
        scale_from_reference: bool = True,
        max_stale_frames: Optional[int] = None,
    ):
        self.lines: Dict[str, LineSegment] = (
            dict(lines) if lines is not None else dict(line_crossing_config.default_lines)
        )
        self.scale_from_reference = scale_from_reference
        self.max_stale_frames = (
            max_stale_frames
            if max_stale_frames is not None
            else line_crossing_config.max_stale_frames
        )

        # Previous centroids and last-seen frame index per track_id
        self._last_centroids: Dict[Any, Point] = {}
        self._last_seen_frame: Dict[Any, int] = {}
        self._frame_index: int = 0

        # Track IDs already counted per region (prevents duplicate counting)
        self.counted_ids: Dict[str, set] = {name: set() for name in self.lines}

        # Counts per region: total, by direction, and by class
        self.counts: Dict[str, Dict[str, Any]] = {
            name: self._empty_region_counts() for name in self.lines
        }

        # Ordered crossing event log
        self.events: List[Dict[str, Any]] = []

    @staticmethod
    def _empty_region_counts() -> Dict[str, Any]:
        return {
            "total": 0,
            "inbound": 0,
            "outbound": 0,
            "by_class": {},
            "by_direction_and_class": {
                "inbound": {},
                "outbound": {},
            },
        }

    def get_scaled_lines(
        self, frame_size: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Tuple[Point, Point]]:
        """Return counting lines scaled to the active frame (width, height)."""
        if frame_size is None or not self.scale_from_reference:
            return {
                name: ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
                for name, (p1, p2) in self.lines.items()
            }
        fw, fh = frame_size
        sx = fw / float(line_crossing_config.reference_width)
        sy = fh / float(line_crossing_config.reference_height)
        return {
            name: (
                (p1[0] * sx, p1[1] * sy),
                (p2[0] * sx, p2[1] * sy),
            )
            for name, (p1, p2) in self.lines.items()
        }

    def update(
        self,
        tracks: List[Dict[str, Any]],
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Update line-crossing state with current frame tracks.

        Args:
            tracks: List of track dicts with 'track_id', 'bbox' ([x1,y1,x2,y2]), 'class_name'.
            frame_size: Optional (width, height) of the active frame.

        Returns:
            Dictionary of per-region crossing counts.
        """
        self._frame_index += 1
        scaled_lines = self.get_scaled_lines(frame_size)

        for track in tracks:
            tid = track.get("track_id")
            bbox = track.get("bbox")
            if tid is None or not bbox or len(bbox) < 4:
                continue

            cls_name = str(track.get("class_name", "vehicle")).lower()
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            curr_pt: Point = (cx, cy)

            prev_pt = self._last_centroids.get(tid)
            if prev_pt is not None and (curr_pt[0] != prev_pt[0] or curr_pt[1] != prev_pt[1]):
                for region_name, (q1, q2) in scaled_lines.items():
                    if tid in self.counted_ids[region_name]:
                        continue

                    crossed, direction = segments_intersect(prev_pt, curr_pt, q1, q2)
                    if crossed and direction in ("inbound", "outbound"):
                        self.counted_ids[region_name].add(tid)
                        reg = self.counts[region_name]
                        reg["total"] += 1
                        reg[direction] += 1
                        reg["by_class"][cls_name] = reg["by_class"].get(cls_name, 0) + 1
                        dir_cls = reg["by_direction_and_class"][direction]
                        dir_cls[cls_name] = dir_cls.get(cls_name, 0) + 1

                        self.events.append({
                            "frame": self._frame_index,
                            "region": region_name,
                            "track_id": tid,
                            "class_name": cls_name,
                            "direction": direction,
                        })

            self._last_centroids[tid] = curr_pt
            self._last_seen_frame[tid] = self._frame_index

        # Prune stale track histories to avoid unbounded memory growth on long videos
        stale_ids = [
            tid
            for tid, last_f in self._last_seen_frame.items()
            if (self._frame_index - last_f) > self.max_stale_frames
        ]
        for tid in stale_ids:
            self._last_centroids.pop(tid, None)
            self._last_seen_frame.pop(tid, None)

        return self.get_summary()

    def get_summary(self) -> Dict[str, Dict[str, Any]]:
        """Return a deep-safe summary of crossing counts per region."""
        return {
            name: {
                "total": data["total"],
                "inbound": data["inbound"],
                "outbound": data["outbound"],
                "by_class": dict(data["by_class"]),
                "by_direction_and_class": {
                    "inbound": dict(data["by_direction_and_class"]["inbound"]),
                    "outbound": dict(data["by_direction_and_class"]["outbound"]),
                },
            }
            for name, data in self.counts.items()
        }

    def export_csv(self) -> str:
        """Export region crossing counts and event log as CSV string."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Region", "Total Crossings", "Inbound", "Outbound", "By Class"])
        for name, data in self.counts.items():
            writer.writerow([
                name,
                data["total"],
                data["inbound"],
                data["outbound"],
                json.dumps(data["by_class"]),
            ])
        writer.writerow([])
        writer.writerow(["Frame", "Region", "Track ID", "Class", "Direction"])
        for ev in self.events:
            writer.writerow([
                ev["frame"],
                ev["region"],
                ev["track_id"],
                ev["class_name"],
                ev["direction"],
            ])
        return buf.getvalue()

    def export_json(self) -> str:
        """Export region crossing summary and events as JSON string."""
        return json.dumps(
            {
                "summary": self.get_summary(),
                "events": self.events,
            },
            indent=2,
            default=str,
        )

    def reset(self) -> None:
        """Reset all crossing counts and track histories."""
        self._last_centroids.clear()
        self._last_seen_frame.clear()
        self._frame_index = 0
        self.events.clear()
        for name in self.lines:
            self.counted_ids[name].clear()
            self.counts[name] = self._empty_region_counts()
