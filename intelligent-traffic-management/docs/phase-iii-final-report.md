# Phase III Final Project Report

## 1. Title
Intelligent Traffic Management System Using Computer Vision: Computer Vision Based Traffic Analysis and Adaptive Signal Recommendation

## 2. Abstract
This project presents a software-only traffic-analysis prototype that processes recorded intersection video using OpenCV, YOLOv8, DeepSORT, spatial density estimation, congestion classification and adaptive signal recommendations. The implementation preserves the submitted Phase I scope: it does not directly control physical signal infrastructure. It provides an operator dashboard, CLI tools, annotated video output and tests for configuration, density, congestion and emergency timing invariants.

## 3. Student and Institutional Details
- Students: Supriya (2410031272), Md Saddam Hussain, Keshav Kulshresth and Aditya Kumar Saxena
- Section: 3CSE7
- Degree: B.Tech CSE (AI & ML)
- University: IILM University, Greater Noida
- Academic Session: 2026–2027
- Guide: Dr. Lalit Mohan Gupta
- Expected graduation: 2028

## 4. Problem Statement
Fixed traffic timers allocate signal duration without considering real-time lane demand. Manual monitoring is labor-intensive and error-prone. The prototype uses traffic-camera footage to quantify lane demand and produce bounded, advisory signal timing recommendations.

## 5. Objectives
The system detects and classifies vehicles, maintains tracker identities, counts vehicles in configurable source-resolution ROIs, estimates composite density, classifies congestion, detects emergency-signature classes, recommends adaptive green times and presents findings in Streamlit.

## 6. Scope
The in-scope implementation accepts MP4/AVI/MOV video, analyzes a single software-defined intersection, and emits dashboard recommendations. Physical signal actuation, city-wide coordination, enforcement, ANPR and roadside hardware deployment are explicitly out of scope.

## 7. Methodology
Video frames are decoded with OpenCV. YOLOv8 detects COCO vehicle classes. DeepSORT maintains track IDs. Vehicles are counted when their track center lies inside an ROI. Density combines saturated vehicle count and bounding-box occupancy. Congestion is LOW below 0.35, MEDIUM below 0.70 and HIGH at or above 0.70. Normal operation allocates green time proportionally within 15–90 seconds. Emergency preemption assigns 45 seconds to the priority lane and 15 seconds to others.

## 8. Implementation Status
- Completed: environment and video telemetry, YOLO and DeepSORT integration, resized ROI counting, density and congestion logic, adaptive green allocation, emergency logic, CLI, dashboard and annotated output.
- Empirically pending: mAP, MOTA/IDSW, MAPE, GPU throughput and controlled waiting-time validation. These require verified ground-truth datasets or controlled traffic simulation and must not be fabricated.

## 9. Testing
The automated suite contains nine tests covering configuration, density bounds, congestion thresholds, emergency lane detection, emergency preemption, missing-weight behavior, ROI scaling and timing invariants. All nine pass. Live detector readiness was verified on the bundled and parent traffic videos. The 1080p 5-second pipeline run was stopped after repeated CPU processing exceeded 15 minutes; no performance metric was inferred from it.

## 10. Limitations
- Emergency classes are limited by available pretrained COCO/emergency weights.
- ROI counting depends on camera calibration.
- DeepSORT identity persistence varies with occlusion.
- YOLO accuracy varies with weather and lighting.
- Recommendations are advisory and require traffic-engineer and safety-system validation.

## 11. Future Scope
Add calibrated polygon ROIs and tripwires, fine-tuned emergency-vehicle models, multi-camera fusion, SUMO/CityFlow benchmarks, GPU profiling, ground-truth datasets and safety-gated hardware integration.

## 12. References
Use the verified bibliography in `docs/references.md` and the submitted literature survey.
