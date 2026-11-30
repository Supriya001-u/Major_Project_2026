"""
Reproducible Comparative Experiments: Controller A (Fixed) vs Controller B (Density-Based) vs Controller C (TReS)
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Evaluates all three controllers across 8 controlled traffic scenarios:
  1. Stable traffic
  2. Sudden traffic increase
  3. Fluctuating traffic
  4. Temporary detection loss
  5. Tracking interruptions
  6. Unequal regional demand
  7. Empty traffic
  8. Heavy traffic

Saves raw CSV/JSON data and comparison charts to results/tres_comparison/.
All scenarios here are controlled simulations and are labeled as such.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import signal_config
from src.traffic_analysis.signal_advisor import calculate_adaptive_signal_times
from src.traffic_analysis.tres_engine import (
    RegionObservation,
    TReSConfig,
    TReSEngine,
)


def build_scenarios() -> Dict[str, List[Dict[str, RegionObservation]]]:
    """Build 8 deterministic, reproducible synthetic traffic scenarios."""
    return {
        "1_stable_traffic": [
            {
                "Region A": RegionObservation(density=0.50, vehicle_count=12, track_count=10),
                "Region B": RegionObservation(density=0.35, vehicle_count=8, track_count=7),
            }
            for _ in range(15)
        ],
        "2_sudden_increase": [
            {
                "Region A": RegionObservation(density=0.20 if i < 5 else 0.85,
                                              vehicle_count=5 if i < 5 else 21,
                                              track_count=4 if i < 5 else 18),
                "Region B": RegionObservation(density=0.25, vehicle_count=6, track_count=5),
            }
            for i in range(15)
        ],
        "3_fluctuating_traffic": [
            {
                "Region A": RegionObservation(
                    density=0.80 if i % 2 == 0 else 0.15,
                    vehicle_count=20 if i % 2 == 0 else 4,
                    track_count=16 if i % 2 == 0 else 3,
                ),
                "Region B": RegionObservation(
                    density=0.20 if i % 2 == 0 else 0.75,
                    vehicle_count=5 if i % 2 == 0 else 19,
                    track_count=4 if i % 2 == 0 else 15,
                ),
            }
            for i in range(16)
        ],
        "4_temporary_detection_loss": [
            {
                "Region A": RegionObservation(
                    density=0.0 if i in (5, 6, 10) else 0.65,
                    vehicle_count=0 if i in (5, 6, 10) else 16,
                    track_count=0 if i in (5, 6, 10) else 14,
                ),
                "Region B": RegionObservation(density=0.30, vehicle_count=7, track_count=6),
            }
            for i in range(15)
        ],
        "5_tracking_interruptions": [
            {
                "Region A": RegionObservation(
                    density=0.60,
                    vehicle_count=15,
                    track_count=0 if i % 3 == 1 else 12,
                ),
                "Region B": RegionObservation(
                    density=0.40,
                    vehicle_count=10,
                    track_count=0 if i % 4 == 2 else 8,
                ),
            }
            for i in range(15)
        ],
        "6_unequal_regional_demand": [
            {
                "Region A": RegionObservation(density=0.88, vehicle_count=22, track_count=19),
                "Region B": RegionObservation(density=0.08, vehicle_count=2, track_count=2),
            }
            for _ in range(15)
        ],
        "7_empty_traffic": [
            {
                "Region A": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
                "Region B": RegionObservation(density=0.0, vehicle_count=0, track_count=0),
            }
            for _ in range(12)
        ],
        "8_heavy_traffic": [
            {
                "Region A": RegionObservation(density=0.92, vehicle_count=24, track_count=21),
                "Region B": RegionObservation(density=0.85, vehicle_count=21, track_count=18),
            }
            for _ in range(15)
        ],
    }


def evaluate_scenario(name: str, steps: List[Dict[str, RegionObservation]]) -> Dict:
    regions = ["Region A", "Region B"]
    g_def = signal_config.default_green_time

    tres = TReSEngine(region_names=regions)

    prev_b = {r: g_def for r in regions}
    prev_c = {r: g_def for r in regions}
    changes_b = 0
    changes_c = 0
    greens_a, greens_b, greens_c = [], [], []
    step_records = []

    for idx, obs_map in enumerate(steps):
        densities = {r: obs_map[r].density for r in regions}

        # Controller A: Fixed-time
        ga = {r: g_def for r in regions}

        # Controller B: Baseline density-based
        res_b = calculate_adaptive_signal_times(densities)
        gb = res_b["green_times"]
        if idx > 0:
            for r in regions:
                if gb[r] != prev_b[r]:
                    changes_b += 1
        prev_b = dict(gb)

        # Controller C: TReS
        tres.push_observations(obs_map)
        res_c = tres.recommend()
        gc = res_c["green_times"]
        if idx > 0:
            for r in regions:
                if gc[r] != prev_c[r]:
                    changes_c += 1
        prev_c = dict(gc)

        greens_a.append(ga["Region A"])
        greens_b.append(gb["Region A"])
        greens_c.append(gc["Region A"])

        step_records.append({
            "scenario": name,
            "step": idx,
            "density_A": obs_map["Region A"].density,
            "density_B": obs_map["Region B"].density,
            "green_A_fixed": ga["Region A"],
            "green_B_fixed": ga["Region B"],
            "green_A_adaptive": gb["Region A"],
            "green_B_adaptive": gb["Region B"],
            "green_A_tres": gc["Region A"],
            "green_B_tres": gc["Region B"],
            "reliability_A": res_c["tres_scores"]["Region A"]["reliability_score"],
            "reliability_B": res_c["tres_scores"]["Region B"]["reliability_score"],
        })

    std_b = float(np.std(greens_b))
    std_c = float(np.std(greens_c))

    return {
        "scenario": name,
        "steps": len(steps),
        "changes_A": 0,
        "changes_B": changes_b,
        "changes_C": changes_c,
        "std_green_A_fixed": 0.0,
        "std_green_A_adaptive": round(std_b, 2),
        "std_green_A_tres": round(std_c, 2),
        "stability_improvement_pct": round((changes_b - changes_c) / max(1, changes_b) * 100, 1),
        "records": step_records,
    }


def main() -> None:
    out_dir = REPO_ROOT / "results" / "tres_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = build_scenarios()
    summaries = []
    all_records = []

    for name, steps in scenarios.items():
        res = evaluate_scenario(name, steps)
        all_records.extend(res.pop("records"))
        summaries.append(res)

    # Save summary JSON
    summary_payload = {
        "simulation_note": "Controlled synthetic scenarios for reproducible comparison of Fixed, Density-Adaptive, and TReS controllers.",
        "parameters": {
            "min_green_s": signal_config.min_green_time,
            "max_green_s": signal_config.max_green_time,
            "default_green_s": signal_config.default_green_time,
            "target_cycle_s": signal_config.target_cycle_time,
            "tres_history_window": TReSConfig().history_window,
            "tres_alpha": TReSConfig().alpha,
            "tres_beta": TReSConfig().beta,
            "tres_reliability_threshold": TReSConfig().reliability_threshold,
            "tres_change_threshold_s": TReSConfig().change_threshold,
        },
        "scenarios": summaries,
    }
    with open(out_dir / "comparative_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Save step-by-step CSV
    if all_records:
        with open(out_dir / "comparative_steps.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
            writer.writeheader()
            writer.writerows(all_records)

    # Plot comparison chart: Recommendation Changes per Scenario
    names = [s["scenario"].replace("_", " ") for s in summaries]
    cb = [s["changes_B"] for s in summaries]
    cc = [s["changes_C"] for s in summaries]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.patch.set_facecolor("#ffffff")
    ax.bar(x - w / 2, cb, w, label="Controller B: Density-Based Adaptive", color="#94a3b8")
    ax.bar(x + w / 2, cc, w, label="Controller C: Proposed TReS", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Number of Signal Recommendation Changes")
    ax.set_title("Recommendation Stability Across 8 Controlled Traffic Scenarios (Lower = More Stable)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "stability_comparison.png", dpi=180)
    plt.close(fig)

    print("Saved comparative results to:", out_dir)
    for s in summaries:
        print(
            f"  {s['scenario']:28s} | B changes={s['changes_B']:2d} | C(TReS) changes={s['changes_C']:2d} "
            f"| std_B={s['std_green_A_adaptive']:5.2f} | std_C={s['std_green_A_tres']:5.2f}"
        )


if __name__ == "__main__":
    main()
