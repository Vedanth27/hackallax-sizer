"""Turbine performance map: torque and power vs rpm at every 10 Hz sample.

This is the turbine side's deliverable to the generator side. The generator code
reads it and picks the gear ratio (and load) that maximises electrical energy.

At each sample k the torque line is exact for the off-design model:
    torque_k(rpm) = stall_torque[k] * (1 - rpm / runaway_rpm[k])
    power_k(rpm)  = torque_k(rpm) * rpm * pi/30

Turbine-only figures of merit (no gearbox/generator assumptions):
    design_rpm          energy if the shaft is held at the design rpm
    best_constant_rpm   energy at the single constant rpm that maximises it
                        (what a fixed gear ratio + steady load approximates)
    max_power_tracking  energy if the load tracks peak power at every instant
                        (upper bound: rpm = runaway/2)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sizer.interfaces import TurbineShaftModel

RPM_TO_RAD = np.pi / 30.0
OBJECTIVES = ("best_constant_rpm", "design_rpm", "max_power_tracking")


@dataclass
class TurbineMap:
    time: np.ndarray            # s, 10 Hz grid
    rpm: np.ndarray             # rpm grid
    torque: np.ndarray          # N*m, shape (len(time), len(rpm)), clipped at >= 0
    power: np.ndarray           # W, same shape
    stall_torque: np.ndarray    # N*m per sample
    runaway_rpm: np.ndarray     # rpm per sample
    metrics: dict               # energies [J] and rpms


def turbine_energy_metrics(shaft: TurbineShaftModel) -> dict:
    t, S, R = shaft.time, shaft.stall_torque, shaft.runaway_rpm
    valid = R > 0
    S_over_R = np.where(valid, S / np.where(valid, R, 1.0), 0.0)
    # E(n) = (pi/30) * [ n * int(S) - n^2 * int(S/R) ]  ->  maximised at n* = int(S) / (2 int(S/R))
    iS, iSR = float(np.trapezoid(S, t)), float(np.trapezoid(S_over_R, t))
    n_best = iS / (2 * iSR) if iSR > 0 else 0.0

    def energy_at(n: float) -> float:
        p = np.maximum(S * (1 - n / np.where(valid, R, np.inf)), 0.0) * n * RPM_TO_RAD
        return float(np.trapezoid(p, t))

    n_design = float(shaft.design.rpm) if shaft.design is not None else n_best
    p_track = S * R / 4 * RPM_TO_RAD
    return {
        "design_rpm": n_design, "energy_design_rpm_j": energy_at(n_design),
        "best_constant_rpm": n_best, "energy_best_constant_rpm_j": energy_at(n_best),
        "energy_max_power_tracking_j": float(np.trapezoid(p_track, t)),
        "peak_power_w": float(p_track.max()),
    }


def objective_energy(metrics: dict, objective: str) -> float:
    key = {"best_constant_rpm": "energy_best_constant_rpm_j", "design_rpm": "energy_design_rpm_j",
           "max_power_tracking": "energy_max_power_tracking_j"}
    if objective not in key:
        raise ValueError(f"turbine.objective must be one of {OBJECTIVES}, got '{objective}'")
    return metrics[key[objective]]


def build_map(shaft: TurbineShaftModel, map_cfg: dict) -> TurbineMap:
    rpm_max = map_cfg.get("rpm_max") or float(np.max(shaft.runaway_rpm))
    rpm = np.linspace(0.0, float(rpm_max), int(map_cfg.get("n_rpm", 61)))
    S, R = shaft.stall_torque[:, None], shaft.runaway_rpm[:, None]
    torque = np.maximum(S * (1 - rpm[None, :] / np.where(R > 0, R, np.inf)), 0.0)
    power = torque * rpm[None, :] * RPM_TO_RAD
    return TurbineMap(time=shaft.time, rpm=rpm, torque=torque, power=power, stall_torque=shaft.stall_torque,
                      runaway_rpm=shaft.runaway_rpm, metrics=turbine_energy_metrics(shaft))


def export_map(tmap: TurbineMap, design_info: dict, out_dir: Path) -> list[Path]:
    """Write the generator-side hand-off files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    long_path, lines_path, meta_path = (out_dir / "turbine_map.csv", out_dir / "turbine_torque_lines.csv",
                                        out_dir / "turbine_map_meta.json")
    with open(long_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "rpm", "torque_Nm", "power_W"])
        for k, t in enumerate(tmap.time):
            for j, n in enumerate(tmap.rpm):
                w.writerow([f"{t:.1f}", f"{n:.1f}", f"{tmap.torque[k, j]:.6g}", f"{tmap.power[k, j]:.6g}"])
    with open(lines_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "stall_torque_Nm", "runaway_rpm"])
        for t, s, r in zip(tmap.time, tmap.stall_torque, tmap.runaway_rpm):
            w.writerow([f"{t:.1f}", f"{s:.6g}", f"{r:.6g}"])
    meta = {
        "description": "Turbine shaft torque/power vs rpm at 10 Hz. torque(t, rpm) = stall_torque(t) * "
                       "(1 - rpm/runaway_rpm(t)), clipped at 0. turbine_map.csv is that line sampled on an rpm grid.",
        "sample_rate_hz": float(1.0 / (tmap.time[1] - tmap.time[0])), "duration_s": float(tmap.time[-1]),
        "metrics": tmap.metrics, "design": design_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    return [long_path, lines_path, meta_path]
