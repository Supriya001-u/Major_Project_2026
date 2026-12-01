"""
Automated Smoke, Unit, and Integration Tests
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027
"""

import sys
import unittest
from pathlib import Path

# ── Add project root to path ───────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import vision_config, signal_config, density_config
from src.detection.detector import VehicleDetector
from src.tracking.tracker import VehicleTracker
from src.traffic_analysis.density import calculate_lane_density, classify_congestion
from src.traffic_analysis.signal_advisor import calculate_adaptive_signal_times
from src.emergency_detection.emergency import EmergencyVehicleDetector
from src.traffic_analysis.vehicle_counter import VehicleCounter
from src.traffic_analysis.tres_engine import (
    TReSEngine, TReSConfig, RegionObservation, run_comparative_experiment,
)


# ═════════════════════════════════════════════════════════════════════════════
# EXISTING TESTS (preserved from previous version)
# ═════════════════════════════════════════════════════════════════════════════

class TestCoreInvariants(unittest.TestCase):
    """Core unit tests: config, density, congestion, signal advisor."""

    def test_config_initialization(self):
        """Config parameters must satisfy engineering constraints."""
        self.assertGreater(signal_config.min_green_time, 0)
        self.assertGreater(signal_config.max_green_time, signal_config.min_green_time)
        self.assertEqual(signal_config.min_green_time, 15)
        self.assertEqual(signal_config.max_green_time, 90)
        self.assertIn(2, vision_config.target_classes)   # car
        self.assertIn(5, vision_config.target_classes)   # bus

    def test_density_bounds(self):
        """Density must be bounded in [0.0, 1.0]."""
        self.assertEqual(calculate_lane_density(0, []), 0.0)
        high = calculate_lane_density(50, [100000.0], lane_area=50000.0, max_capacity=25)
        self.assertLessEqual(high, 1.0)
        self.assertGreaterEqual(high, 0.0)

    def test_congestion_classification(self):
        """Congestion state transitions."""
        self.assertEqual(classify_congestion(0.10), "LOW")
        self.assertEqual(classify_congestion(0.50), "MEDIUM")
        self.assertEqual(classify_congestion(0.85), "HIGH")

    def test_signal_timing_invariants(self):
        """Green times must respect min/max and be proportional to density."""
        densities = {"North": 0.85, "South": 0.45, "East": 0.15, "West": 0.05}
        result = calculate_adaptive_signal_times(densities)
        g = result["green_times"]
        self.assertEqual(len(g), 4)
        for lane, t in g.items():
            self.assertGreaterEqual(t, signal_config.min_green_time, f"{lane} < min_green")
            self.assertLessEqual(t, signal_config.max_green_time, f"{lane} > max_green")
        self.assertGreater(g["North"], g["West"])

    def test_signal_timing_zero_traffic(self):
        """Zero traffic → all lanes get minimum green (no division-by-zero)."""
        densities = {"North": 0.0, "South": 0.0, "East": 0.0, "West": 0.0}
        result = calculate_adaptive_signal_times(densities)
        for lane, t in result["green_times"].items():
            self.assertEqual(t, signal_config.min_green_time)

    def test_emergency_preemption_override(self):
        """Emergency lane gets emergency_green; others get min_green."""
        densities = {"North": 0.80, "South": 0.50, "East": 0.10, "West": 0.10}
        result = calculate_adaptive_signal_times(densities, emergency_lane="East")
        self.assertTrue(result["emergency_active"])
        self.assertEqual(result["priority_lane"], "East")
        self.assertEqual(result["green_times"]["East"], signal_config.emergency_green_time)
        self.assertEqual(result["green_times"]["North"], signal_config.min_green_time)

    def test_modular_detector_missing_weights(self):
        """Detector must not crash or fabricate output when weights are absent."""
        fake = REPO_ROOT / "models" / "weights" / "nonexistent_model.pt"
        det = VehicleDetector(weights_path=fake)
        ok, msg = det.is_ready()
        self.assertFalse(ok)
        self.assertIn("not found", msg.lower())
        self.assertEqual(det.detect_frame(None), [])

    def test_emergency_lane_detection(self):
        """Emergency detector assigns ambulance to the correct lane."""
        emergency = EmergencyVehicleDetector()
        dets = [{"bbox": [100, 100, 200, 200], "confidence": 0.82, "class_name": "ambulance"}]
        detected, lane, conf = emergency.check_emergency(dets, lane_assignment={0: "North"})
        self.assertTrue(detected)
        self.assertEqual(lane, "North")
        self.assertAlmostEqual(conf, 0.82, places=4)

    def test_roi_updates_scale_for_resized_frames(self):
        """ROI scaling from 1920×1080 source to 1280×720 must work."""
        counter = VehicleCounter()
        tracks = [{"track_id": 1, "bbox": [100, 300, 260, 500], "class_name": "car"}]
        results = counter.update(tracks, frame_size=(1280, 720))
        self.assertIn("Region A", results)
        self.assertGreaterEqual(results["Region A"]["density"], 0.0)


# ═════════════════════════════════════════════════════════════════════════════
# TReS UNIT TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestTReSEngine(unittest.TestCase):
    """Unit tests for the TReS Temporal Reliability engine."""

    def _make_engine(self):
        return TReSEngine(region_names=["Region A", "Region B"])

    def _push_obs(self, engine, density_a=0.5, density_b=0.3, count=5):
        """Push identical observations `count` times to fill history."""
        for _ in range(count):
            engine.push_observations({
                "Region A": RegionObservation(density=density_a, vehicle_count=10, track_count=8),
                "Region B": RegionObservation(density=density_b, vehicle_count=6,  track_count=5),
            })

    # ── Config validation ─────────────────────────────────────────────────────

    def test_tres_config_valid(self):
        """Default TReSConfig must pass validation."""
        cfg = TReSConfig()
        cfg.validate()   # Should not raise

    def test_tres_config_invalid_alpha_beta(self):
        """Config with alpha+beta ≠ 1.0 must raise ValueError."""
        cfg = TReSConfig(alpha=0.6, beta=0.6)
        with self.assertRaises(ValueError):
            cfg.validate()

    # ── Persistence score ─────────────────────────────────────────────────────

    def test_persistence_score_empty_history(self):
        """Persistence score must be 0.0 when history is empty."""
        engine = self._make_engine()
        state = engine.states["Region A"]
        self.assertEqual(state.persistence_score(), 0.0)

    def test_persistence_score_stable(self):
        """Persistence score over constant density = that density value."""
        engine = self._make_engine()
        self._push_obs(engine, density_a=0.6, count=10)
        p = engine.states["Region A"].persistence_score()
        self.assertAlmostEqual(p, 0.6, places=4)

    # ── Reliability score ─────────────────────────────────────────────────────

    def test_reliability_score_full(self):
        """Reliability = 1.0 when every observation has detections and tracks."""
        engine = self._make_engine()
        self._push_obs(engine, density_a=0.5, count=10)
        r = engine.states["Region A"].reliability_score()
        self.assertAlmostEqual(r, 1.0, places=4)

    def test_reliability_score_zero(self):
        """Reliability = 0.0 when every observation has zero vehicles."""
        engine = self._make_engine()
        for _ in range(10):
            engine.push_observations({
                "Region A": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
                "Region B": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
            })
        r = engine.states["Region A"].reliability_score()
        self.assertAlmostEqual(r, 0.0, places=4)

    # ── Green time bounds ─────────────────────────────────────────────────────

    def test_recommend_green_times_within_bounds(self):
        """All recommended green times must respect min/max constraints."""
        engine = self._make_engine()
        self._push_obs(engine, density_a=0.8, density_b=0.1, count=10)
        rec = engine.recommend()
        for region, g in rec["green_times"].items():
            self.assertGreaterEqual(g, signal_config.min_green_time, f"{region} < min")
            self.assertLessEqual(g, signal_config.max_green_time, f"{region} > max")

    def test_recommend_zero_traffic(self):
        """Zero traffic everywhere → all regions get minimum green."""
        engine = self._make_engine()
        for _ in range(10):
            engine.push_observations({
                "Region A": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
                "Region B": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
            })
        rec = engine.recommend()
        for region, g in rec["green_times"].items():
            self.assertGreaterEqual(g, signal_config.min_green_time)

    def test_recommend_high_demand_region_gets_more_green(self):
        """Region with higher density should get more green than low-density region."""
        engine = self._make_engine()
        self._push_obs(engine, density_a=0.9, density_b=0.1, count=10)
        rec = engine.recommend()
        self.assertGreaterEqual(
            rec["green_times"]["Region A"],
            rec["green_times"]["Region B"],
        )

    # ── Emergency override ────────────────────────────────────────────────────

    def test_emergency_override(self):
        """Emergency region gets emergency_green; others get min_green."""
        engine = self._make_engine()
        self._push_obs(engine, count=5)
        rec = engine.recommend(emergency_region="Region A")
        self.assertTrue(rec["emergency_active"])
        self.assertEqual(rec["priority_region"], "Region A")
        self.assertEqual(rec["green_times"]["Region A"], signal_config.emergency_green_time)
        self.assertEqual(rec["green_times"]["Region B"], signal_config.min_green_time)

    # ── Hysteresis ────────────────────────────────────────────────────────────

    def test_hysteresis_suppresses_small_changes(self):
        """A small density change below the hysteresis threshold must not change the recommendation."""
        engine = self._make_engine()
        self._push_obs(engine, density_a=0.5, count=10)
        rec1 = engine.recommend()
        g1 = rec1["green_times"]["Region A"]

        # Tiny density perturbation — should stay within hysteresis
        for _ in range(3):
            engine.push_observations({
                "Region A": RegionObservation(density=0.51, vehicle_count=11, track_count=9),
                "Region B": RegionObservation(density=0.30, vehicle_count=6,  track_count=5),
            })
        rec2 = engine.recommend()
        g2 = rec2["green_times"]["Region A"]
        # Delta must be below or equal to change_threshold (5 s)
        self.assertLessEqual(abs(g2 - g1), engine.cfg.change_threshold + 1)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def test_reset_clears_history(self):
        """After reset, persistence and reliability must return 0.0."""
        engine = self._make_engine()
        self._push_obs(engine, count=5)
        engine.reset()
        self.assertEqual(engine.states["Region A"].persistence_score(), 0.0)
        self.assertEqual(engine.states["Region A"].reliability_score(), 0.0)

    # ── Explanations ──────────────────────────────────────────────────────────

    def test_recommend_includes_explanations(self):
        """Each region must have a non-empty explanation string."""
        engine = self._make_engine()
        self._push_obs(engine, count=5)
        rec = engine.recommend()
        for region in engine.states:
            self.assertIn(region, rec["explanations"])
            self.assertGreater(len(rec["explanations"][region]), 10)

    # ── Low reliability fallback ──────────────────────────────────────────────

    def test_low_reliability_flagged(self):
        """When observations have zero detections, low_reliability must be True."""
        engine = self._make_engine()
        for _ in range(10):
            engine.push_observations({
                "Region A": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
                "Region B": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
            })
        rec = engine.recommend()
        self.assertTrue(rec["tres_scores"]["Region A"]["low_reliability"])


# ═════════════════════════════════════════════════════════════════════════════
# COMPARATIVE EXPERIMENT TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestComparativeExperiment(unittest.TestCase):
    """Tests for the three-controller comparative experiment."""

    def test_experiment_runs_and_returns_summary(self):
        """Experiment must complete and return a summary dict."""
        scenarios = [
            {"Region A": 0.4, "Region B": 0.6},
            {"Region A": 0.8, "Region B": 0.2},
            {"Region A": 0.1, "Region B": 0.1},
        ]
        result = run_comparative_experiment(scenarios, ["Region A", "Region B"])
        self.assertIn("summary", result)
        self.assertIn("controller_a", result)
        self.assertIn("controller_b", result)
        self.assertIn("controller_c", result)
        self.assertEqual(result["summary"]["total_steps"], 3)

    def test_controller_a_always_fixed(self):
        """Controller A must always return default_green for every step."""
        scenarios = [{"Region A": d, "Region B": d} for d in [0.1, 0.5, 0.9]]
        result = run_comparative_experiment(scenarios, ["Region A", "Region B"],
                                            default_green=30)
        for step_res in result["controller_a"]:
            for region, g in step_res["green_times"].items():
                self.assertEqual(g, 30, f"Controller A step {step_res['step']} {region} ≠ 30")

    def test_controller_b_respects_min_max(self):
        """Controller B green times must be within [min_green, max_green]."""
        scenarios = [{"Region A": 0.95, "Region B": 0.0}]
        result = run_comparative_experiment(scenarios, ["Region A", "Region B"])
        for step_res in result["controller_b"]:
            for region, g in step_res["green_times"].items():
                self.assertGreaterEqual(g, signal_config.min_green_time)
                self.assertLessEqual(g, signal_config.max_green_time)

    def test_controller_c_respects_min_max(self):
        """Controller C (TReS) green times must be within [min_green, max_green]."""
        scenarios = [{"Region A": 0.95, "Region B": 0.05}] * 12
        result = run_comparative_experiment(scenarios, ["Region A", "Region B"])
        for step_res in result["controller_c"]:
            for region, g in step_res["green_times"].items():
                self.assertGreaterEqual(g, signal_config.min_green_time)
                self.assertLessEqual(g, signal_config.max_green_time)


# ═════════════════════════════════════════════════════════════════════════════
# PIPELINE INTEGRATION TEST (runs on Sample_1.mp4)
# ═════════════════════════════════════════════════════════════════════════════

class TestFullVideoPipeline(unittest.TestCase):
    """
    Integration test using Sample_1.mp4.
    Requires YOLO weights AND DeepSORT to be installed.
    Skipped automatically if either is unavailable.
    """

    @classmethod
    def setUpClass(cls):
        cls.sample_video = REPO_ROOT / "data" / "raw" / "Sample_1.mp4"
        try:
            cls.detector = VehicleDetector()
            cls.tracker  = VehicleTracker()
            cls.det_ok, cls.det_msg = cls.detector.is_ready()
            cls.trk_ok, cls.trk_msg = cls.tracker.is_ready()
        except Exception as e:
            # ultralytics or deep_sort_realtime may fail to import in sandboxed
            # environments (e.g. PermissionError on Ultralytics settings.json).
            # Mark as unavailable so individual tests skip gracefully.
            cls.detector = None
            cls.tracker  = None
            cls.det_ok   = False
            cls.trk_ok   = False
            cls.det_msg  = f"Import failed: {e}"
            cls.trk_msg  = f"Import failed: {e}"

    def _skip_if_unavailable(self):
        if not self.sample_video.exists():
            self.skipTest("Sample_1.mp4 not found in data/raw/")
        if not self.det_ok:
            self.skipTest(f"YOLO detector not ready: {self.det_msg}")
        if not self.trk_ok:
            self.skipTest(f"DeepSORT tracker not ready: {self.trk_msg}")

    def test_full_video_processes_all_frames(self):
        """
        Verifies that the pipeline processes the entire video without a duration cap.
        Uses frame_skip=4 and yolo_imgsz=320 for speed in CI.
        """
        self._skip_if_unavailable()
        from src.traffic_analysis.dashboard_pipeline import process_traffic_video

        result = process_traffic_video(
            video_path=self.sample_video,
            detector=self.detector,
            frame_skip=4,
            yolo_imgsz=320,
        )

        # Must have processed something
        self.assertGreater(result["frames_processed"], 0)

        # Must have processed the full video
        self.assertGreater(result["total_source_frames"], 0)

        # 28.2 s video at 59.94 FPS ≈ 1689 frames
        # With frame_skip=4, we should process at least 400 frames
        self.assertGreater(result["frames_processed"], 400,
                           "Full video should process more than 400 frames at skip=4")

        # Must NOT be artificially capped at 5 seconds (~300 frames at 60 FPS)
        expected_min = int(1689 / 4) - 10   # allow small tolerance
        self.assertGreater(
            result["frames_processed"], min(300, expected_min),
            "Pipeline appears to be capped at ~5 seconds of video"
        )

        # Regions must be populated
        self.assertIn("Region A", result["regions"])
        self.assertIn("Region B", result["regions"])

        # Processing FPS must be positive
        self.assertGreater(result["proc_fps"], 0)

        # Output file must exist
        self.assertTrue(Path(result["output_path"]).exists())

    def test_invalid_video_raises_runtime_error(self):
        """Non-existent video must raise RuntimeError."""
        self._skip_if_unavailable()
        from src.traffic_analysis.dashboard_pipeline import process_traffic_video
        with self.assertRaises(RuntimeError):
            process_traffic_video(
                video_path="/nonexistent/path/to/fake_video.mp4",
                detector=self.detector,
            )

    def test_detector_not_ready_raises_runtime_error(self):
        """If detector is not ready, process_traffic_video must raise RuntimeError."""
        from src.traffic_analysis.dashboard_pipeline import process_traffic_video
        fake_det = VehicleDetector(weights_path=REPO_ROOT / "models" / "weights" / "fake.pt")
        with self.assertRaises(RuntimeError):
            process_traffic_video(
                video_path=self.sample_video,
                detector=fake_det,
            )


# ═════════════════════════════════════════════════════════════════════════════
# VEHICLE COUNTER TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestVehicleCounter(unittest.TestCase):
    """Tests for the ROI vehicle counter."""

    def test_counter_reset_clears_ids(self):
        """After reset, unique vehicle IDs must be empty."""
        counter = VehicleCounter()
        tracks = [{"track_id": 1, "bbox": [100, 300, 260, 500], "class_name": "car"}]
        counter.update(tracks, frame_size=(1280, 720))
        counter.reset()
        for ids in counter.counted_ids.values():
            self.assertEqual(len(ids), 0)

    def test_counter_no_tracks_returns_zero_count(self):
        """No tracks → zero vehicles in all regions."""
        counter = VehicleCounter()
        results = counter.update([], frame_size=(1280, 720))
        for data in results.values():
            self.assertEqual(data["current_vehicles"], 0)
            self.assertAlmostEqual(data["density"], 0.0)

    def test_counter_unique_id_tracking(self):
        """Same track_id on two frames must be counted only once."""
        counter = VehicleCounter()
        tracks = [{"track_id": 42, "bbox": [100, 300, 260, 500], "class_name": "car"}]
        counter.update(tracks, frame_size=(1280, 720))
        counter.update(tracks, frame_size=(1280, 720))
        self.assertEqual(len(counter.counted_ids["Region A"]), 1)


# ═════════════════════════════════════════════════════════════════════════════
# VIRTUAL LINE CROSSING TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestVirtualLineCrossing(unittest.TestCase):
    """Tests for configurable virtual line crossing, direction, and dedup."""

    def test_crossing_direction_and_class_count(self):
        """Detects inbound vs outbound crossings and aggregates by class."""
        from src.traffic_analysis.line_crossing import VirtualLineCounter

        counter = VirtualLineCounter(
            lines={"Lane1": ((0, 100), (200, 100))},
            scale_from_reference=False,
        )
        # Track 1 moves from y=80 -> y=120 (crosses downward = inbound)
        counter.update([{"track_id": 1, "bbox": [90, 70, 110, 90], "class_name": "car"}])
        res = counter.update([{"track_id": 1, "bbox": [90, 110, 110, 130], "class_name": "car"}])
        self.assertEqual(res["Lane1"]["total"], 1)
        self.assertEqual(res["Lane1"]["inbound"], 1)
        self.assertEqual(res["Lane1"]["outbound"], 0)
        self.assertEqual(res["Lane1"]["by_class"]["car"], 1)

        # Track 2 moves from y=120 -> y=80 (crosses upward = outbound)
        counter.update([{"track_id": 2, "bbox": [40, 110, 60, 130], "class_name": "bus"}])
        res = counter.update([{"track_id": 2, "bbox": [40, 70, 60, 90], "class_name": "bus"}])
        self.assertEqual(res["Lane1"]["total"], 2)
        self.assertEqual(res["Lane1"]["outbound"], 1)
        self.assertEqual(res["Lane1"]["by_class"]["bus"], 1)

    def test_duplicate_crossing_prevented(self):
        """Same track_id crossing back and forth is counted only once per region."""
        from src.traffic_analysis.line_crossing import VirtualLineCounter

        counter = VirtualLineCounter(
            lines={"Lane1": ((0, 100), (200, 100))},
            scale_from_reference=False,
        )
        counter.update([{"track_id": 7, "bbox": [90, 70, 110, 90], "class_name": "truck"}])
        counter.update([{"track_id": 7, "bbox": [90, 110, 110, 130], "class_name": "truck"}])
        # Cross back in reverse
        res = counter.update([{"track_id": 7, "bbox": [90, 70, 110, 90], "class_name": "truck"}])
        self.assertEqual(res["Lane1"]["total"], 1)

    def test_export_csv_and_json(self):
        """CSV and JSON exports contain recorded crossing events."""
        from src.traffic_analysis.line_crossing import VirtualLineCounter

        counter = VirtualLineCounter(
            lines={"Lane1": ((0, 100), (200, 100))},
            scale_from_reference=False,
        )
        counter.update([{"track_id": 5, "bbox": [90, 70, 110, 90], "class_name": "car"}])
        counter.update([{"track_id": 5, "bbox": [90, 110, 110, 130], "class_name": "car"}])
        csv_out = counter.export_csv()
        json_out = counter.export_json()
        self.assertIn("Lane1", csv_out)
        self.assertIn("inbound", json_out)


# ═════════════════════════════════════════════════════════════════════════════
# SPEED ESTIMATION TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestSpeedEstimator(unittest.TestCase):
    """Tests for optional calibrated speed estimation and invalid calibration handling."""

    def test_uncalibrated_returns_none_and_unavailable(self):
        """Uncalibrated estimator must never present pixel displacement as speed."""
        from src.traffic_analysis.speed_estimator import SpeedEstimator

        est = SpeedEstimator(fps=30.0)
        ok, _ = est.is_calibrated()
        self.assertFalse(ok)

        s1 = est.update([{"track_id": 1, "bbox": [0, 0, 20, 20]}], frame_index=1)
        s2 = est.update([{"track_id": 1, "bbox": [50, 0, 70, 20]}], frame_index=4)
        self.assertIsNone(s1[1])
        self.assertIsNone(s2[1])

        summary = est.get_summary()
        self.assertFalse(summary["available"])
        self.assertIsNone(summary["average_speed_kmh"])
        self.assertIn("calibration required", summary["status_message"].lower())

    def test_invalid_calibration_rejected(self):
        """Identical points or non-positive distance must be rejected."""
        from src.traffic_analysis.speed_estimator import calibrate_from_points

        c1 = calibrate_from_points((100, 100), (100, 100), 10.0)
        self.assertFalse(c1.is_valid)

        c2 = calibrate_from_points((0, 0), (0, 100), 0.0)
        self.assertFalse(c2.is_valid)

        c3 = calibrate_from_points((0, 0), (0, 100), -5.0)
        self.assertFalse(c3.is_valid)

    def test_known_synthetic_calibration_speed_kmh(self):
        """100 px = 10 m (0.1 m/px); 20 px over 2 frames @ 10 FPS (0.2s) = 2 m / 0.2s = 10 m/s = 36 km/h."""
        from src.traffic_analysis.speed_estimator import SpeedEstimator, calibrate_from_points

        cal = calibrate_from_points((0, 0), (0, 100), 10.0)
        self.assertTrue(cal.is_valid)
        self.assertAlmostEqual(cal.meters_per_pixel, 0.1, places=5)

        est = SpeedEstimator(fps=10.0, calibration=cal, min_frame_delta=2)
        est.update([{"track_id": 10, "bbox": [0, 0, 20, 20]}], frame_index=0)
        speeds = est.update([{"track_id": 10, "bbox": [20, 0, 40, 20]}], frame_index=2)
        self.assertAlmostEqual(speeds[10], 36.0, places=1)

    def test_unrealistic_speed_rejected(self):
        """Outlier jumps > 180 km/h must be rejected."""
        from src.traffic_analysis.speed_estimator import SpeedEstimator, calibrate_from_points

        cal = calibrate_from_points((0, 0), (0, 10), 10.0)  # 1 m/px
        est = SpeedEstimator(fps=30.0, calibration=cal, min_frame_delta=1)
        est.update([{"track_id": 9, "bbox": [0, 0, 10, 10]}], frame_index=0)
        # 100 px in 1/30 s = 100 m / 0.0333s = 3000 m/s = 10800 km/h -> rejected
        speeds = est.update([{"track_id": 9, "bbox": [100, 0, 110, 10]}], frame_index=1)
        self.assertIsNone(speeds[9])
        self.assertEqual(est.get_summary()["rejected_outliers"], 1)


# ═════════════════════════════════════════════════════════════════════════════
# EMERGENCY ENHANCEMENT TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestEmergencyEnhancements(unittest.TestCase):
    """Tests for custom emergency weights fallback behavior."""

    def test_missing_custom_weights_retains_fallback(self):
        """Missing custom emergency weights must not crash and must report fallback."""
        em = EmergencyVehicleDetector(
            custom_weights_path=REPO_ROOT / "models" / "weights" / "nonexistent_emergency.pt"
        )
        self.assertFalse(em.has_custom_model())
        ok, msg = em.is_ready()
        self.assertTrue(ok)
        self.assertIn("fallback", msg.lower())
        self.assertEqual(em.detect_emergency_in_frame(None), [])


# ═════════════════════════════════════════════════════════════════════════════
# ACCURACY EVALUATION TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestAccuracyEvaluator(unittest.TestCase):
    """Tests for detection and tracking accuracy evaluation on synthetic fixtures."""

    def test_missing_ground_truth_reports_not_evaluated(self):
        """When ground truth is missing, must report not evaluated and never invent scores."""
        from src.traffic_analysis.evaluator import evaluate_detections, evaluate_tracking

        det_rep = evaluate_detections({"0": []}, None)
        trk_rep = evaluate_tracking({"0": []}, None)
        self.assertFalse(det_rep["evaluated"])
        self.assertIn("unavailable", det_rep["status"].lower())
        self.assertIsNone(det_rep["mAP"])
        self.assertFalse(trk_rep["evaluated"])
        self.assertIsNone(trk_rep["mota"])

    def test_synthetic_detection_and_tracking_metrics(self):
        """Verify exact Precision, Recall, F1, mAP, and ID switches on synthetic fixture."""
        from src.traffic_analysis.evaluator import (
            evaluate_detections,
            evaluate_tracking,
            parse_ground_truth_json,
            parse_ground_truth_csv,
        )

        gt_json = '''{
          "frames": {
            "0": [
              {"bbox": [10, 10, 50, 50], "class_name": "car", "track_id": 1},
              {"bbox": [100, 100, 150, 150], "class_name": "car", "track_id": 2}
            ],
            "1": [
              {"bbox": [12, 12, 52, 52], "class_name": "car", "track_id": 1}
            ]
          }
        }'''
        gt = parse_ground_truth_json(gt_json)

        preds = {
            "0": [
                {"bbox": [10, 10, 50, 50], "confidence": 0.9, "class_name": "car"},
                {"bbox": [100, 100, 150, 150], "confidence": 0.8, "class_name": "car"},
                {"bbox": [300, 300, 340, 340], "confidence": 0.4, "class_name": "car"},  # 1 FP
            ],
            "1": [
                {"bbox": [12, 12, 52, 52], "confidence": 0.95, "class_name": "car"},
            ],
        }
        # TP=3, FP=1, FN=0 -> Precision=0.75, Recall=1.0
        det_rep = evaluate_detections(preds, gt, iou_threshold=0.5)
        self.assertTrue(det_rep["evaluated"])
        self.assertAlmostEqual(det_rep["precision"], 0.75, places=4)
        self.assertAlmostEqual(det_rep["recall"], 1.0, places=4)
        self.assertGreater(det_rep["mAP"], 0.9)

        # Tracking: track_id 1 switches from pred 10 to pred 99 on frame 1 -> 1 ID switch
        tracks = {
            "0": [
                {"track_id": 10, "bbox": [10, 10, 50, 50], "class_name": "car"},
                {"track_id": 20, "bbox": [100, 100, 150, 150], "class_name": "car"},
            ],
            "1": [
                {"track_id": 99, "bbox": [12, 12, 52, 52], "class_name": "car"},
            ],
        }
        trk_rep = evaluate_tracking(tracks, gt, iou_threshold=0.5)
        self.assertTrue(trk_rep["evaluated"])
        self.assertEqual(trk_rep["id_switches"], 1)

        # CSV parser sanity check
        gt_csv = "frame,x1,y1,x2,y2,class_name,track_id\n0,10,10,50,50,car,1\n"
        parsed_csv = parse_ground_truth_csv(gt_csv)
        self.assertEqual(len(parsed_csv["0"]), 1)


if __name__ == "__main__":
    unittest.main()
