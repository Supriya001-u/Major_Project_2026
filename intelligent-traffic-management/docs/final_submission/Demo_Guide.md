# Live Demonstration Guide
**Intelligent Traffic Management System Using Computer Vision (with TReS)**  
**B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026–2027**  
**Student:** Supriya (2410031272) | **Guide:** Dr. Lalit Mohan Gupta

---

## 1. Pre-Demo Checklist (Before Entering the Room)

Run these commands in PowerShell to verify the environment, tests, and model weights:

```powershell
cd "C:\Users\supri\OneDrive\Desktop\Major_Project_2026\intelligent-traffic-management"

# 1. Verify Python environment and packages
python src/main.py --check-env

# 2. Verify YOLO weights exist
Test-Path "models\weights\yolov8n.pt"

# 3. Verify default sample video exists
Test-Path "data\raw\Sample_1.mp4"

# 4. Run unit tests (fast check, skipping slow full-video integration if needed, or run full suite)
python -m unittest tests.test_smoke.TestCoreInvariants tests.test_smoke.TestTReSEngine tests.test_smoke.TestComparativeExperiment tests.test_smoke.TestVehicleCounter -v
```

---

## 2. Launch the Dashboard

```powershell
cd "C:\Users\supri\OneDrive\Desktop\Major_Project_2026\intelligent-traffic-management"
streamlit run src/dashboard/app.py
```

Open **`http://localhost:8501`** in Chrome or Edge.

---

## 3. Step-by-Step Live Demonstration Sequence (5–7 Minutes)

### Step 1: Overview Tab (1 min)
- Point out the project title, team details, and scope: **software-only prototype** (does not directly control physical traffic lights).
- Show the **System Status** sidebar: OpenCV, NumPy, YOLOv8n (`yolov8n.pt`), DeepSORT tracker, Adaptive Signal Engine, and TReS Engine.
- Highlight the configurable **Frame skip** and **YOLO image size** sliders in the sidebar for CPU optimization.

### Step 2: Traffic Analysis Tab — Full Video Processing (2 min)
- Confirm `Sample_1.mp4` is selected (1920 × 1080, 59.94 FPS, 1,689 frames, 28.2 s).
- Set `Frame skip = 4` and `YOLO image size = 320` in the sidebar for fast live CPU demonstration (or `Frame skip = 2, imgsz = 640` for higher accuracy).
- Click **▶ Run Traffic Analysis**.
- Point out:
  - Real-time progress bar, elapsed time, processing FPS, and estimated remaining time.
  - **No 5-second limit**: all 28.2 seconds (first frame to last frame) are processed.
  - **Cancel** button is available at any time.
- Once complete, show:
  - Annotated output video with green ROI boxes, blue bounding boxes, and persistent DeepSORT track IDs.
  - Region Statistics table (`Region A` and `Region B`: peak vehicles, unique tracker IDs, average & peak density, peak congestion).
  - **Download Results CSV / JSON** buttons.

### Step 3: Signal Recommendations Tab (1 min)
- Show the three-controller comparison:
  - **Controller A**: Fixed-time baseline (30 s per region).
  - **Controller B**: Density-based adaptive baseline (`signal_advisor.py`).
  - **Controller C**: Proposed **TReS** method.
- Show the grouped bar chart comparing recommended green times against the 30 s fixed baseline and min/max safety bounds (15 s – 90 s).

### Step 4: TReS Explanation Tab (1.5 min)
- Expand **Region A** and **Region B** cards to show:
  - Current Density $D_i$ (measured), Persistence Score $P_i$, Detection Reliability $R_i$, Effective TReS Score $T_i^{\text{eff}}$, and the human-readable explanation.
- Scroll to **TReS Mathematical Model** to explain $P_i$, $R_i$, $T_i^{\text{eff}}$, hysteresis ($\pm 5\text{ s}$), and anti-starvation boost.
- Click **Run Comparative Experiment** to demonstrate Controller A vs B vs C on synthetic scenarios.

### Step 5: Live Video Tab (30 sec)
- Show **Webcam** and **RTSP / Network stream** input options, Start/Stop buttons, and camera release handling.
- Explain clearly that live processing FPS depends on CPU/GPU hardware.

### Step 6: System Architecture & Status Tabs (30 sec)
- Show the end-to-end pipeline diagram, source file mapping, implementation status table, and unit test evidence.

---

## 4. Backup CLI Commands (If Browser Demo Needs CLI Verification)

```powershell
# Run comparative experiments and regenerate charts/CSV
python src/traffic_analysis/run_experiments.py

# Run CLI simulation with emergency preemption
python src/main.py --simulate --emergency

# Inspect video metadata via CLI
python src/main.py --video "data\raw\Sample_1.mp4"
```
