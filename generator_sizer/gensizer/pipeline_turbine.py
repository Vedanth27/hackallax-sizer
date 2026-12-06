"""The real turbine: curves from the turbine sizer at the repo root (sizer/, config.yaml).

Two ways in, both returning the same LinearTurbine (stall torque and runaway speed
at every 10 Hz sample, plus rotor inertia):

    from_results(folder)      read the hand-off files a finished turbine run wrote
                              (turbine_torque_lines.csv, turbine_map_meta.json). Needs numpy only.
    from_config(config, set)  run the turbine sizer now: air blowdown -> turbine design ->
                              torque lines. Needs the project venv (FullFlow, RocketTurbines,
                              CoolProp). `set` changes any of its inputs by dotted name.
"""
import json
import math
import os
import sys

import numpy as np

from .turbine import RPM, LinearTurbine

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CACHE = {}


def _turbine(time, stall, runaway_rpm, J, omega_max, info):
    runaway_rpm = np.asarray(runaway_rpm, float)
    stall = np.where(runaway_rpm > 0, np.asarray(stall, float), 0.0)
    turbine = LinearTurbine(time, stall, runaway_rpm * RPM, J, omega_max)
    turbine.info = info
    return turbine


def _describe(d, J, where, omega_max):
    limit = "" if math.isinf(omega_max) else f", rotor speed limit {omega_max / RPM:.0f} rpm"
    return (f"Turbine curves from the turbine sizer ({where}): {d['rpm']:.0f} rpm design speed, "
            f"{d['mean_diameter_mm']:g} mm mean diameter, {100 * d['eta_ts']:.0f} % efficiency at the "
            f"design point, {J * 1e3:g} g·m² rotor{limit}")


def from_results(folder, inertia=None, omega_max=None):
    """Turbine from the files in a turbine run's output folder, e.g. results/baseline.
    omega_max defaults to the run's tip-speed limit (from performance.json, when present)."""
    lines = os.path.join(folder, "turbine_torque_lines.csv")
    meta_path = os.path.join(folder, "turbine_map_meta.json")
    for path in (lines, meta_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run the turbine side first (python run.py at the "
                                    "repo root), or point turbine.folder at its output folder.")
    data = np.genfromtxt(lines, delimiter=",", names=True)
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    d = meta["design"]
    J = float(d["rotor_inertia_kg_m2"]) if inertia is None else float(inertia)
    perf = os.path.join(folder, "performance.json")
    if omega_max is None and os.path.exists(perf):
        with open(perf, encoding="utf-8") as fh:
            tip = json.load(fh).get("limits", {}).get("tip_speed_m_s")
        if tip and tip.get("value"):  # tip speed scales with rpm
            omega_max = float(d["rpm"]) * RPM * float(tip["max"]) / float(tip["value"])
    omega_max = math.inf if omega_max is None else omega_max
    turbine = _turbine(data["time_s"], data["stall_torque_Nm"], data["runaway_rpm"], J, omega_max,
                       {"design": d, "metrics": meta.get("metrics", {}), "feasible": True})
    turbine.note = _describe(d, J, os.path.basename(os.path.normpath(folder)) + " run", omega_max)
    return turbine


def from_config(config, overrides=None, inertia=None, omega_max=None):
    """Run the turbine sizer for `config` (the repo's config.yaml) with optional overrides
    {dotted.name: value}. omega_max defaults to the lower of the turbine's tip-speed limit and
    drivetrain.limits.turbine_max_rpm (bearings). The result is kept in memory, and the air blowdown is cached on
    disk by the turbine sizer, so repeated calls are fast."""
    config = os.path.abspath(config)
    overrides = dict(overrides or {})
    key = (config, os.path.getmtime(config), json.dumps(overrides, sort_keys=True), inertia, omega_max)
    if key in _CACHE:
        return _CACHE[key]
    if REPO not in sys.path:
        sys.path.append(REPO)
    try:
        from sizer.config import load_config
        from sizer.pipeline import get_fluids, run_turbine_side
    except ImportError as err:
        raise RuntimeError(
            f"turbine source 'turbine_sizer' runs the turbine sizer, which needs the project venv "
            f"(missing package: {err.name}). Start this program with the venv's Python "
            f"({os.path.join(REPO, '.venv', 'Scripts', 'python')}), or use source: turbine_map to read "
            f"a finished turbine run.") from err
    cfg = load_config(config, overrides)
    out = cfg["run"]["output_dir"]
    if not os.path.isabs(out):  # keep the blowdown cache next to config.yaml, whatever the working folder
        cfg["run"]["output_dir"] = os.path.join(os.path.dirname(config), out)
    cfg["run"]["make_plots"] = False
    design, shaft, tmap = run_turbine_side(cfg, get_fluids(cfg))
    d = {"rpm": design.rpm, "mean_diameter_mm": float(cfg["turbine"]["mean_diameter_mm"]),
         "eta_ts": design.eta_ts, "shaft_power_w": design.shaft_power,
         "rotor_inertia_kg_m2": shaft.rotor_inertia}
    J = float(shaft.rotor_inertia) if inertia is None else float(inertia)
    d_tip = design.geometry.get("D_tip")
    if omega_max is None:  # the lower of the tip-speed limit and the bearing limit in config.yaml
        bearing = (cfg.get("drivetrain", {}).get("limits") or {}).get("turbine_max_rpm")
        tip = 2.0 * float(cfg["turbine"]["limits"]["max_tip_speed_m_s"]) / float(d_tip) if d_tip else math.inf
        omega_max = min(tip, float(bearing) * RPM if bearing else math.inf)
    turbine = _turbine(shaft.time, shaft.stall_torque, shaft.runaway_rpm, J, omega_max,
                       {"design": d, "metrics": tmap.metrics, "feasible": bool(design.feasible),
                        "message": design.message})
    turbine.note = _describe(d, J, os.path.basename(config), omega_max)
    if overrides:
        turbine.note += "; changed: " + ", ".join(f"{k} = {v}" for k, v in overrides.items())
    if not design.feasible:
        turbine.note += f". THIS TURBINE BREAKS ITS OWN LIMITS: {design.message}"
    _CACHE[key] = turbine
    return turbine
