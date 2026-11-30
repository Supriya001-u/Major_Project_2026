"""
TReS: Temporal Reliability and Explainable Signal Recommendation Engine
Intelligent Traffic Management System Using Computer Vision
B.Tech Major Project (AI & ML) | IILM University, Greater Noida | 2026-2027

Proposed Research Contribution — separate from the baseline signal advisor.

## Concept

The baseline signal advisor (signal_advisor.py) recommends green times purely from
the INSTANTANEOUS density at each update. This creates two practical problems:

  1. Recommendation instability: a single noisy or missing detection frame causes
     the recommended green time to change unnecessarily, which would be disruptive
     in a real signal controller.

  2. Blind trust in measurements: when the detector is unreliable (low confidence,
     track loss, occlusion), the system should weight those observations less rather
     than acting on them directly.

TReS solves both problems by combining THREE factors:

  A. Traffic demand  — current density and congestion level.
  B. Temporal persistence — has congestion been consistent over the past N frames?
  C. Detection & tracking reliability — how trustworthy are the current observations?

## Mathematical Formulation

### A. Demand score D_i  (identical to baseline)
  D_i = rho_i  ∈ [0, 1]

### B. Temporal persistence score P_i  ∈ [0, 1]
  Let H_i = {rho_i(t-k), ..., rho_i(t)} be the recent history (window W).
  P_i = mean(H_i)
  This smooths out temporary drops or spikes.

### C. Reliability score R_i  ∈ [0, 1]
  R_i combines:
    r_det = proportion of history frames where vehicle_count > 0  (detection hit rate)
    r_trk = proportion of history frames where any track was confirmed

  R_i = 0.5 * r_det + 0.5 * r_trk

  When R_i is low (< reliability_threshold), the system falls back to the PREVIOUS
  stable recommendation rather than making a large change from an unreliable observation.

### D. Combined TReS score  ∈ [0, 1]
  T_i = alpha * D_i + beta * P_i     (alpha + beta = 1.0)
  T_i is then scaled by R_i before recommendation:
  T_i_effective = R_i * T_i + (1 - R_i) * P_i   (reliability-weighted blend)

  When R_i = 1.0 (fully reliable): T_i_effective = T_i  (use current + history)
  When R_i = 0.0 (fully unreliable): T_i_effective = P_i  (use only history)

### E. Green time recommendation
  G_i = clamp(G_min + T_i_effective * budget, G_min, G_max)
  budget = G_max - G_min  (proportional allocation uses normalised scores)

  With proportional allocation:
  budget_global = target_cycle - m*G_min - m*(yellow + all_red)
  G_i = G_min + (T_i_effective / sum(T_j_effective)) * budget_global
  Clamped to [G_min, G_max].

### F. Anti-fluctuation hysteresis
  The recommended green time only changes if:
  |G_i_new - G_i_prev| >= change_threshold (default 5 s)
  Otherwise the previous recommendation is preserved.

### G. Anti-starvation (max wait) enforcement
  If a region has been receiving only minimum green for >= max_wait_cycles consecutive
  cycles, it is given at least G_min + boost_seconds regardless of its demand.

## Parameters (all configurable)
  - history_window : int = 10        (observations to retain)
  - alpha          : float = 0.4     (weight for current demand vs persistence)
  - beta           : float = 0.6     (weight for temporal persistence)
  - reliability_threshold: float = 0.4  (below this → fallback to history)
  - change_threshold : int = 5       (seconds; hysteresis for recommendation change)
  - max_wait_cycles  : int = 3       (cycles before starvation boost)
  - boost_seconds    : int = 10      (bonus added to minimum when starvation detected)
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.config import signal_config


# ════════════════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class TReSConfig:
    """Configurable parameters for the TReS engine."""
    history_window: int = 10
    """Number of recent observations to retain per region."""

    alpha: float = 0.4
    """Weight for current instantaneous demand in the TReS score (0-1)."""

    beta: float = 0.6
    """Weight for temporal persistence in the TReS score (0-1). alpha+beta must equal 1.0."""

    reliability_threshold: float = 0.4
    """Reliability score below which the engine falls back to history-only estimate."""

    change_threshold: int = 5
    """Minimum green-time change (seconds) required before updating a recommendation (hysteresis)."""

    max_wait_cycles: int = 3
    """Number of consecutive minimum-green cycles before starvation boost is applied."""

    boost_seconds: int = 10
    """Bonus seconds added to minimum when starvation is detected."""

    def validate(self) -> None:
        """Raise ValueError if configuration is inconsistent."""
        if not math.isclose(self.alpha + self.beta, 1.0, abs_tol=1e-6):
            raise ValueError(f"alpha + beta must equal 1.0 (got {self.alpha + self.beta:.4f})")
        if not (0 < self.alpha <= 1):
            raise ValueError("alpha must be in (0, 1]")
        if not (0 < self.beta <= 1):
            raise ValueError("beta must be in (0, 1]")


tres_default_config = TReSConfig()


# ════════════════════════════════════════════════════════════════════════════════
# Per-region observation window
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class RegionObservation:
    """Single-frame observation for a region."""
    density: float
    vehicle_count: int
    track_count: int


@dataclass
class RegionState:
    """Running state maintained by TReS for a single region."""
    name: str
    history: deque = field(default_factory=lambda: deque(maxlen=10))
    last_green: int = 0
    consecutive_min_green_cycles: int = 0

    def push(self, obs: RegionObservation, window: int) -> None:
        self.history = deque(self.history, maxlen=window)
        self.history.append(obs)

    # ── Persistence score ────────────────────────────────────────────────────
    def persistence_score(self) -> float:
        """Average density over the history window (smoothed demand)."""
        if not self.history:
            return 0.0
        return sum(o.density for o in self.history) / len(self.history)

    # ── Reliability score ────────────────────────────────────────────────────
    def reliability_score(self) -> float:
        """
        Fraction of recent frames with any detection (r_det) and any track (r_trk),
        averaged together.  Returns 0.0 if no history.
        """
        if not self.history:
            return 0.0
        n = len(self.history)
        r_det = sum(1 for o in self.history if o.vehicle_count > 0) / n
        r_trk = sum(1 for o in self.history if o.track_count > 0) / n
        return 0.5 * r_det + 0.5 * r_trk


# ════════════════════════════════════════════════════════════════════════════════
# TReS Engine
# ════════════════════════════════════════════════════════════════════════════════

class TReSEngine:
    """
    TReS: Temporal Reliability and Explainable Signal Recommendation Engine.

    Usage
    -----
    engine = TReSEngine(region_names=["Region A", "Region B"])

    # On each processed frame, push the current observations:
    engine.push_observations({"Region A": obs_a, "Region B": obs_b})

    # When a signal update is needed, generate recommendations:
    recommendation = engine.recommend()
    """

    def __init__(
        self,
        region_names: List[str],
        config: TReSConfig = None,
        min_green: int = None,
        max_green: int = None,
        yellow_time: int = None,
        all_red: int = None,
        target_cycle: int = None,
        emergency_green: int = None,
    ):
        self.cfg = config or tres_default_config
        self.cfg.validate()

        self.g_min = min_green if min_green is not None else signal_config.min_green_time
        self.g_max = max_green if max_green is not None else signal_config.max_green_time
        self.yellow = yellow_time if yellow_time is not None else signal_config.yellow_time
        self.all_red = all_red if all_red is not None else signal_config.all_red_clearance
        self.target_cycle = target_cycle if target_cycle is not None else signal_config.target_cycle_time
        self.emerg_green = emergency_green if emergency_green is not None else signal_config.emergency_green_time

        self.states: Dict[str, RegionState] = {
            name: RegionState(name=name) for name in region_names
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def push_observations(self, observations: Dict[str, RegionObservation]) -> None:
        """
        Record a new observation for each region.

        Parameters
        ----------
        observations : dict
            Mapping from region name to RegionObservation(density, vehicle_count, track_count).
        """
        for name, obs in observations.items():
            if name not in self.states:
                self.states[name] = RegionState(name=name)
            self.states[name].push(obs, self.cfg.history_window)

    def recommend(
        self,
        emergency_region: Optional[str] = None,
    ) -> Dict:
        """
        Generate TReS green-time recommendations for all regions.

        Parameters
        ----------
        emergency_region : str, optional
            If set, that region gets emergency_green; all others get g_min.

        Returns
        -------
        dict with:
            green_times       : dict[str, int]
            tres_scores       : dict[str, dict]  (per-region breakdown)
            emergency_active  : bool
            priority_region   : str or None
            total_cycle_time  : int
            explanations      : dict[str, str]
        """
        m = len(self.states)
        if m == 0:
            return _empty_recommendation()

        # ── Emergency override ────────────────────────────────────────────────
        if emergency_region and emergency_region in self.states:
            green_times = {}
            explanations = {}
            for name in self.states:
                if name == emergency_region:
                    green_times[name] = self.emerg_green
                    explanations[name] = (
                        f"EMERGENCY PRIORITY: Region {name} is granted "
                        f"{self.emerg_green}s priority green clearance."
                    )
                else:
                    green_times[name] = self.g_min
                    explanations[name] = (
                        f"Safety minimum {self.g_min}s while emergency clearance "
                        f"is active on {emergency_region}."
                    )
            total_cycle = sum(green_times.values()) + m * (self.yellow + self.all_red)
            return {
                "green_times": green_times,
                "tres_scores": {n: {} for n in self.states},
                "emergency_active": True,
                "priority_region": emergency_region,
                "total_cycle_time": total_cycle,
                "explanations": explanations,
            }

        # ── Compute per-region TReS scores ────────────────────────────────────
        tres_data: Dict[str, Dict] = {}
        effective_scores: Dict[str, float] = {}

        for name, state in self.states.items():
            d_i = state.history[-1].density if state.history else 0.0
            p_i = state.persistence_score()
            r_i = state.reliability_score()

            # Combined TReS score (before reliability weighting)
            t_raw = self.cfg.alpha * d_i + self.cfg.beta * p_i

            # Reliability-weighted blend
            if r_i >= self.cfg.reliability_threshold:
                t_eff = t_raw          # Trust current observations
            else:
                # Fall back to history-based estimate weighted by reliability
                t_eff = r_i * t_raw + (1.0 - r_i) * p_i

            # Starvation check
            starvation = state.consecutive_min_green_cycles >= self.cfg.max_wait_cycles

            tres_data[name] = {
                "current_density": round(d_i, 4),
                "persistence_score": round(p_i, 4),
                "reliability_score": round(r_i, 4),
                "tres_score_raw": round(t_raw, 4),
                "tres_score_effective": round(t_eff, 4),
                "low_reliability": r_i < self.cfg.reliability_threshold,
                "starvation_boost": starvation,
            }
            effective_scores[name] = t_eff

        # ── Proportional green allocation from effective scores ───────────────
        total_clearance = m * (self.yellow + self.all_red)
        base_green_sum = m * self.g_min
        variable_budget = max(0, self.target_cycle - total_clearance - base_green_sum)

        total_eff = sum(effective_scores.values())

        raw_greens: Dict[str, int] = {}
        for name, t_eff in effective_scores.items():
            if total_eff > 1e-6:
                share = t_eff / total_eff
            else:
                share = 1.0 / m
            allocated = int(round(self.g_min + share * variable_budget))
            raw_greens[name] = max(self.g_min, min(self.g_max, allocated))

        # ── Starvation boost ──────────────────────────────────────────────────
        green_times: Dict[str, int] = {}
        for name in self.states:
            g = raw_greens[name]
            if tres_data[name]["starvation_boost"]:
                g = min(self.g_max, g + self.cfg.boost_seconds)
            green_times[name] = g

        # ── Hysteresis: suppress small changes ───────────────────────────────
        for name, state in self.states.items():
            if state.last_green > 0:
                delta = abs(green_times[name] - state.last_green)
                if delta < self.cfg.change_threshold:
                    green_times[name] = state.last_green  # Keep previous

        # ── Update state ──────────────────────────────────────────────────────
        for name, state in self.states.items():
            prev = state.last_green
            new_g = green_times[name]
            state.last_green = new_g
            if new_g == self.g_min:
                state.consecutive_min_green_cycles += 1
            else:
                state.consecutive_min_green_cycles = 0

        # ── Build explanations ────────────────────────────────────────────────
        explanations: Dict[str, str] = {}
        for name, td in tres_data.items():
            parts = []
            if td["low_reliability"]:
                parts.append(
                    f"⚠ LOW RELIABILITY (R={td['reliability_score']:.2f} < {self.cfg.reliability_threshold}): "
                    "Using history-weighted estimate."
                )
            else:
                parts.append(
                    f"Reliability OK (R={td['reliability_score']:.2f})."
                )
            parts.append(
                f"Demand D={td['current_density']:.3f}, "
                f"Persistence P={td['persistence_score']:.3f}, "
                f"TReS-effective={td['tres_score_effective']:.3f}."
            )
            if td["starvation_boost"]:
                parts.append(
                    f"Anti-starvation boost applied "
                    f"({self.cfg.max_wait_cycles} consecutive minimum-green cycles)."
                )
            parts.append(f"Recommended green: {green_times[name]}s.")
            explanations[name] = "  ".join(parts)

        total_cycle = sum(green_times.values()) + total_clearance

        return {
            "green_times": green_times,
            "tres_scores": tres_data,
            "emergency_active": False,
            "priority_region": None,
            "total_cycle_time": total_cycle,
            "explanations": explanations,
        }

    def reset(self) -> None:
        """Reset all history and state (e.g. when a new video is loaded)."""
        for state in self.states.values():
            state.history.clear()
            state.last_green = 0
            state.consecutive_min_green_cycles = 0


# ════════════════════════════════════════════════════════════════════════════════
# Comparative experiment helpers
# ════════════════════════════════════════════════════════════════════════════════

def run_comparative_experiment(
    traffic_scenarios: List[Dict[str, float]],
    region_names: List[str],
    min_green: int = 15,
    max_green: int = 90,
    default_green: int = 30,
    target_cycle: int = 120,
    yellow_time: int = 4,
    all_red: int = 2,
) -> Dict:
    """
    Run three controllers over the same traffic scenarios and compare results.

    Controller A: Fixed-time (each region always gets default_green).
    Controller B: Density-based adaptive (signal_advisor.py baseline).
    Controller C: TReS (this module).

    Parameters
    ----------
    traffic_scenarios : list of dict
        Each dict maps region name → density value [0, 1].
    region_names : list of str
    Returns
    -------
    dict with per-controller results list and summary statistics.
    """
    from src.traffic_analysis.signal_advisor import calculate_adaptive_signal_times

    tres = TReSEngine(
        region_names=region_names,
        min_green=min_green,
        max_green=max_green,
        yellow_time=yellow_time,
        all_red=all_red,
        target_cycle=target_cycle,
    )

    m = len(region_names)
    fixed_cycle = m * default_green + m * (yellow_time + all_red)

    results_A, results_B, results_C = [], [], []
    recommendation_changes_A = 0
    recommendation_changes_B = {n: 0 for n in region_names}
    recommendation_changes_C = {n: 0 for n in region_names}

    prev_B = {n: default_green for n in region_names}
    prev_C = {n: default_green for n in region_names}

    for step, densities in enumerate(traffic_scenarios):
        # Controller A: Fixed time
        a_greens = {n: default_green for n in region_names}
        results_A.append({
            "step": step,
            "green_times": dict(a_greens),
            "total_cycle": fixed_cycle,
        })

        # Controller B: Density-based
        b_res = calculate_adaptive_signal_times(
            densities,
            min_green=min_green,
            max_green=max_green,
            yellow_time=yellow_time,
            all_red=all_red,
            target_cycle_time=target_cycle,
        )
        b_greens = b_res["green_times"]
        for n in region_names:
            if b_greens.get(n, default_green) != prev_B[n]:
                recommendation_changes_B[n] += 1
        prev_B = {n: b_greens.get(n, default_green) for n in region_names}
        results_B.append({
            "step": step,
            "green_times": dict(b_greens),
            "total_cycle": b_res["total_cycle_time"],
        })

        # Controller C: TReS
        obs = {
            n: RegionObservation(
                density=densities.get(n, 0.0),
                vehicle_count=int(densities.get(n, 0.0) * 25),
                track_count=int(densities.get(n, 0.0) * 20),
            )
            for n in region_names
        }
        tres.push_observations(obs)
        c_res = tres.recommend()
        c_greens = c_res["green_times"]
        for n in region_names:
            if c_greens.get(n, default_green) != prev_C[n]:
                recommendation_changes_C[n] += 1
        prev_C = {n: c_greens.get(n, default_green) for n in region_names}
        results_C.append({
            "step": step,
            "green_times": dict(c_greens),
            "total_cycle": c_res["total_cycle_time"],
            "tres_scores": c_res["tres_scores"],
            "explanations": c_res["explanations"],
        })

    total_changes_B = sum(recommendation_changes_B.values())
    total_changes_C = sum(recommendation_changes_C.values())

    return {
        "controller_a": results_A,
        "controller_b": results_B,
        "controller_c": results_C,
        "summary": {
            "total_steps": len(traffic_scenarios),
            "recommendation_changes_A": 0,
            "recommendation_changes_B": total_changes_B,
            "recommendation_changes_C": total_changes_C,
            "stability_improvement_pct": (
                round((total_changes_B - total_changes_C) / max(1, total_changes_B) * 100, 1)
            ),
        },
    }


def _empty_recommendation() -> Dict:
    return {
        "green_times": {},
        "tres_scores": {},
        "emergency_active": False,
        "priority_region": None,
        "total_cycle_time": 0,
        "explanations": {},
    }
