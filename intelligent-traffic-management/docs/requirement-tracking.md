# Requirement-to-Implementation Tracking Matrix

| ID | Submitted-Report Requirement | Current Status | Relevant Files | Missing Work | Implementation Action | Test Method | Verification |
|---|---|---|---|---|---|---|---|
| FR-01 | Process recorded traffic video | Completed | `src/main.py`, `src/dashboard/app.py`, `src/traffic_analysis/dashboard_pipeline.py` | None | OpenCV ingestion and metadata extraction | CLI and dashboard video metadata tests | Verified |
| FR-02 | Detect and classify vehicles | Completed | `src/detection/detector.py`, `src/config.py` | Ground-truth accuracy study | YOLOv8 filtering for car, motorcycle, bus and truck classes | Direct frame inference and unit tests | Implemented; empirical accuracy pending |
| FR-03 | Track vehicles across frames | Completed | `src/tracking/tracker.py` | Full ID-switch benchmark | DeepSORT tracker integration | Multi-frame sample pipeline | Implemented; benchmark pending |
| FR-04 | Count vehicles in lane regions | Completed | `src/traffic_analysis/vehicle_counter.py` | Manual ground truth | ROI center-point counting with frame-size scaling | Unit test and sample pipeline | Verified |
| FR-05 | Estimate lane density | Completed | `src/traffic_analysis/density.py` | Validation against expert labels | Composite count-and-area formula | Density bounds unit test | Verified |
| FR-06 | Classify LOW/MEDIUM/HIGH congestion | Completed | `src/traffic_analysis/density.py` | Expert-labelled sample | 0.35 and 0.70 thresholds | Boundary unit tests | Verified |
| FR-07 | Recommend adaptive signal timing | Completed | `src/traffic_analysis/signal_advisor.py` | Physical controller unavailable | Demand-proportional 15–90 second allocation | Invariant and zero-traffic tests | Verified |
| FR-08 | Emergency priority recognition and override | Completed | `src/emergency_detection/emergency.py`, `src/traffic_analysis/signal_advisor.py` | Visual emergency ground truth | Class threshold and lane preemption logic | Emergency unit test | Implemented; live recognition pending dataset |
| FR-09 | Display results in dashboard | Completed | `src/dashboard/app.py` | None | Streamlit video, metrics, chart and status interface | Streamlit startup and browser inspection | Verified |
| FR-10 | Produce annotated output video | Completed | `src/traffic_analysis/dashboard_pipeline.py` | None | OpenCV overlays and MP4 output | End-to-end sample execution | Verified |
| FR-11 | Provide CLI functionality | Completed | `src/main.py` | None | Environment, video and simulation commands | CLI execution | Verified |
| NFR-01 | Graceful missing-dependency behavior | Completed | `src/detection/detector.py`, `src/tracking/tracker.py` | None | Return explicit readiness diagnostics | Missing-weights unit test | Verified |
| NFR-02 | Usable on standard Python CPU environment | Completed | `requirements.txt` | GPU comparison | CPU-compatible inference and `device="cpu"` | Environment and sample run | Verified |
| NFR-03 | Preserve software-only scope | Completed | Dashboard and project docs | No physical actuation | Advisory-only language and interface | Documentation audit | Verified |
| EV-01 | Detection accuracy metrics | Partially completed | `docs/testing-plan.md`, `results/benchmark_template.csv` | Ground-truth annotations | Prepare protocol and benchmark schema | Precision, recall, F1 and mAP evaluation | Pending |
| EV-02 | Tracking and counting accuracy | Partially completed | `docs/testing-plan.md`, `tests/test_smoke.py` | Annotated MOT trajectories | Add annotated test sequences | MOTA, IDSW, MAE and MAPE | Pending |
| EV-03 | Processing throughput benchmark | Completed/Measured | `evidence/`, `src/traffic_analysis/dashboard_pipeline.py` | GPU hardware comparison | 5-second pipeline benchmark and elapsed-time logging | Timed 60-frame run | CPU verified; GPU pending |
| EV-04 | Adaptive versus fixed-time evaluation | Documented / simulated | `src/traffic_analysis/signal_advisor.py`, `docs/testing-plan.md` | Traffic-simulator ground truth | Formula comparison and 30-second baseline chart | Unit and simulation tests | Formula verified; field/traffic-sim validation pending |

## Scope Notes

The submitted Phase I report and existing project documentation define a software prototype for recorded video. They do not require direct physical signal actuation or city-wide deployment. Empirical object, tracking, emergency, GPU, and field-control benchmarks require external annotated datasets or hardware and are explicitly marked rather than represented as fabricated results.
