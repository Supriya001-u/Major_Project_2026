# Intelligent Traffic Management System Using Computer Vision

**Supriya, Md Saddam Hussain, Keshav Kulshresth, Aditya Kumar Saxena**

**IILM University, Greater Noida, India**

**Supervisor: Dr. Lalit Mohan Gupta**

## Abstract
Urban traffic signals commonly operate on fixed schedules that do not react to directional demand. This paper describes a software prototype for recorded intersection videos that combines YOLOv8 detection, DeepSORT tracking, region counting, composite density estimation and bounded adaptive signal recommendations. An OpenCV pipeline produces an annotated video and Streamlit dashboard. Congestion is classified as LOW, MEDIUM or HIGH. Emergency signatures can trigger a priority lane with a 45-second green interval. The prototype is advisory and does not actuate physical signals. Experimental unit validation confirms timing and density invariants; empirical accuracy and throughput benchmarks remain dataset-dependent.

## Keywords
Computer vision, YOLOv8, DeepSORT, traffic density, congestion classification, adaptive signal control

## I. INTRODUCTION
Fixed-time traffic control may provide the same allocation to congested and free-flow approaches. Camera-based computer vision offers a cost-effective alternative to loop-detector installation for a recorded-video prototype [1]-[3]. The system described here preserves the real-world scope by remaining advisory.

## II. RELATED WORK
YOLO treats object detection as a unified real-time prediction task [1]. DeepSORT combines motion and appearance association to reduce identity switches [2]. Reinforcement-learning approaches demonstrate adaptive intersection control [3], while this project uses a transparent demand-proportional rule suitable for academic verification.

## III. SYSTEM METHODOLOGY
### A. Detection and Tracking
YOLOv8 predicts vehicle bounding boxes for car, motorcycle, bus and truck classes. DeepSORT associates detections with persistent track IDs using its configured motion and appearance models.

### B. Density Estimation
For count \(N\), capacity \(C\), total bounding-box area \(A_b\) and lane area \(A_l\):
\[
\rho=0.5\min(1,N/C)+0.5\min(1,A_b/A_l).
\]

### C. Congestion Classification
\[
s=
\begin{cases}
LOW & \rho<0.35\\
MEDIUM & 0.35\leq\rho<0.70\\
HIGH & \rho\geq0.70.
\end{cases}
\]

### D. Adaptive Timing
For lanes \(k\), target cycle \(C_t\), minimum green \(G_{min}=15\), maximum green \(G_{max}=90\), yellow \(Y=4\), and all-red \(R=2\):
\[
G_k=\operatorname{clamp}(G_{min}+(\rho_k/\sum_j\rho_j)B,C_t,G_{min},G_{max})
\]
where \(B=C_t-M(G_{min}+Y+R)\) for M lanes.

### E. Emergency Override
An emergency-signature detection in lane k triggers \(G_k=45\) seconds while opposing approaches receive 15 seconds plus clearance intervals.

## IV. IMPLEMENTATION
The implementation uses Python, OpenCV, Ultralytics, DeepSORT RealTime and Streamlit. ROI coordinates calibrated to 1920x1080 are scaled to the active frame resolution. The dashboard reports source metadata, regional density, congestion, tracker counts and timing.

## V. TESTING AND RESULTS
A nine-test `unittest` suite passed, covering configuration, bounds, congestion, emergency handling, missing weights and ROI scaling. The detector was confirmed ready on installed weights. CPU execution was used for direct frame and dashboard pipeline validation. A 1080p five-second pipeline run exceeded the local runtime budget and was stopped; no elapsed-time or accuracy score is reported.

## VI. LIMITATIONS
The system is a recorded-video advisory prototype. Its visual accuracy depends on camera perspective and environmental conditions. It does not validate emergency models on dedicated annotated samples and does not compare with live municipal controllers.

## VII. CONCLUSION AND FUTURE WORK
The project demonstrates a complete software pipeline for transparent demand-based signal recommendation. Future work should add calibrated polygon tripwires, emergency fine-tuning, annotated accuracy evaluation, GPU benchmarking and controlled traffic simulation.

## REFERENCES
1. J. Redmon et al., “You Only Look Once: Unified, Real-Time Object Detection,” CVPR, 2016.
2. N. Wojke, A. Bewley, D. Paulus, “Simple Online and Realtime Tracking with a Deep Association Metric,” ICIP, 2017.
3. H. Wei et al., “IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic Light Control,” KDD, 2018.
