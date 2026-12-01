"""
Emergency Vehicle Detection and Priority Management Module
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Supports:
  1. Rule-based emergency class checking on detection dictionaries (fallback).
  2. Optional custom YOLO model trained on emergency vehicle classes
     (e.g., ambulance, fire_truck) with configurable weights path and class mapping.

Important Limitation:
  Standard COCO-pretrained YOLOv8 weights do NOT include ambulance or fire_truck
  classes. Without custom-trained emergency weights, visual emergency detection
  cannot occur automatically and the system retains rule-based fallback only.
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import vision_config

logger = logging.getLogger(__name__)


class EmergencyVehicleDetector:
    """
    Detector and priority manager for emergency vehicles.
    Flags emergency presence and generates preemption triggers.
    """

    def __init__(
        self,
        custom_weights_path: Optional[Path] = None,
        custom_class_mapping: Optional[Dict[int, str]] = None,
        confidence_threshold: Optional[float] = None,
    ):
        self.emergency_classes = {c.lower() for c in vision_config.emergency_classes}
        self.threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else vision_config.emergency_confidence_threshold
        )
        self.custom_weights_path = Path(
            custom_weights_path
            if custom_weights_path is not None
            else vision_config.emergency_weights_path
        )
        self.custom_class_mapping: Dict[int, str] = (
            dict(custom_class_mapping)
            if custom_class_mapping is not None
            else dict(vision_config.emergency_class_mapping)
        )

        self.custom_model: Any = None
        self._custom_model_loaded: bool = False
        self._status_message: str = ""
        self._load_custom_model()

    def _load_custom_model(self) -> bool:
        """Attempt to load optional custom emergency YOLO weights."""
        if not self.custom_weights_path.exists():
            self._custom_model_loaded = False
            self._status_message = (
                "Rule-based emergency fallback active. Custom emergency weights not found at "
                f"'{self.custom_weights_path}'. Standard COCO YOLO weights do not classify "
                "ambulance or fire_truck classes."
            )
            return False

        try:
            try:
                from ultralytics import YOLO  # type: ignore
            except PermissionError:
                os.environ["YOLO_CONFIG_DIR"] = str(Path(tempfile.gettempdir()) / "ultralytics_cfg")
                from ultralytics import YOLO  # type: ignore

            self.custom_model = YOLO(str(self.custom_weights_path))
            self._custom_model_loaded = True
            self._status_message = (
                f"Custom emergency YOLO model loaded from '{self.custom_weights_path}'."
            )
            logger.info(self._status_message)
            return True
        except Exception as e:
            self._custom_model_loaded = False
            self._status_message = (
                f"Rule-based fallback active (failed to load custom emergency model: {e})."
            )
            logger.warning(self._status_message)
            return False

    def has_custom_model(self) -> bool:
        """Return True only if custom emergency YOLO weights are loaded."""
        return self._custom_model_loaded and self.custom_model is not None

    def is_ready(self) -> Tuple[bool, str]:
        """Returns readiness status (rule-based handler is always ready; notes custom model state)."""
        return True, self._status_message

    def detect_emergency_in_frame(
        self, frame: np.ndarray, imgsz: int = 640
    ) -> List[Dict[str, Any]]:
        """
        Run optional custom emergency YOLO inference on a frame.
        Returns empty list safely when custom weights are unavailable.
        """
        if not self.has_custom_model() or frame is None or frame.size == 0:
            return []

        try:
            results = self.custom_model.predict(
                source=frame,
                conf=self.threshold,
                classes=list(self.custom_class_mapping.keys()) if self.custom_class_mapping else None,
                imgsz=int(imgsz),
                device="cpu",
                verbose=False,
            )
            detections: List[Dict[str, Any]] = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = [int(v) for v in box.xyxy[0].tolist()]
                    cls_name = self.custom_class_mapping.get(cls_id, "emergency")
                    detections.append({
                        "bbox": xyxy,
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": cls_name,
                    })
            return detections
        except Exception as e:
            logger.error(f"Error during custom emergency model inference: {e}")
            return []

    def check_emergency(
        self,
        detections: List[Dict[str, Any]],
        lane_assignment: Optional[Dict[int, str]] = None,
    ) -> Tuple[bool, Optional[str], float]:
        """
        Inspects a list of detections for emergency vehicles.

        Args:
            detections: List of detection dictionaries.
            lane_assignment: Optional mapping from detection index to lane/region ID.

        Returns:
            Tuple of (is_emergency, affected_lane, max_confidence).
        """
        if not detections:
            return False, None, 0.0

        max_conf = 0.0
        target_lane = None
        detected = False

        for idx, det in enumerate(detections):
            c_name = str(det.get("class_name", "")).lower()
            conf = float(det.get("confidence", 0.0))

            if any(emerg in c_name for emerg in self.emergency_classes) and conf >= self.threshold:
                detected = True
                if conf > max_conf:
                    max_conf = conf
                    if lane_assignment and idx in lane_assignment:
                        target_lane = lane_assignment[idx]

        return detected, target_lane, max_conf
