"""Read a sizer input file (YAML) and build the objects the solver uses.

See inputs/baseline.yaml for every field. Parameters are addressed by dotted
name, e.g. "gearbox.ratio", which is how the optimizer block refers to them.
"""
import copy
import importlib
import math
import os
import sys

import yaml

from .drivetrain import Drivetrain
from .generator import BY_KEY
from .optimize import Limits
from .turbine import RPM, LinearTurbine, MapTurbine

DEFAULTS = {
    "run": {"duration_s": 30.0, "objective": "energy_30s", "curve_times_s": [0, 10, 20, 30],
            "robustness_torque_scales": [0.8, 1.2]},
    "turbine": {"source": "placeholder"},
    "gearbox": {"ratio": 5.6, "efficiency": 0.92, "inertia_gm2": 0.0},
    "generator": "1hp",
    "load": {"resistance_ohm": 10.0},
    "limits": {"coupling_torque_Nm": 12.0, "fuse_A": 10.0, "voltage_margin": 1.0,
               "current_overload": 1.0},
}
SECTIONS = set(DEFAULTS) | {"name", "optimize"}
OBJECTIVES = {"energy_30s": "energy", "peak_1s": "peak_1s"}  # input name -> SimResult field


def load(path):
    """Read the YAML file, fill in defaults, and reject unknown sections (typos)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    name = os.path.splitext(os.path.basename(path))[0]
    return normalize(raw, os.path.dirname(os.path.abspath(path)), name, where=path)


def normalize(raw, base_dir, name="untitled", where="the input"):
    """Fill defaults into a raw input dict (from a file or the GUI) and check it."""
    unknown = set(raw) - SECTIONS - {"_dir"}
    if unknown:
        raise ValueError(f"unknown section(s) in {where}: {sorted(unknown)}; expected {sorted(SECTIONS)}")
    cfg = copy.deepcopy(DEFAULTS)
    for key, val in raw.items():
        if isinstance(val, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(val)
        else:
            cfg[key] = copy.deepcopy(val)
    cfg.setdefault("name", name)
    cfg["_dir"] = base_dir
    if cfg["run"]["objective"] not in OBJECTIVES:
        raise ValueError(f"run.objective must be one of {sorted(OBJECTIVES)}")
    return cfg


def get(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def put(cfg, dotted, value):
    *parents, leaf = dotted.split(".")
    node = cfg
    for part in parents:
        node = node[part]
    node[leaf] = value


def build_turbine(cfg):
    """Return (Turbine, note). The note says where the curves came from and goes on every plot."""
    t = cfg["turbine"]
    J = (3.0 if t.get("inertia_gm2") is None else t["inertia_gm2"]) * 1e-3
    w_max = t["max_rpm"] * RPM if t.get("max_rpm") else math.inf
    src = t["source"]
    if src == "placeholder":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)
        from placeholder_turbine import placeholder_turbine
        eta, free = t.get("efficiency", 0.25), t.get("free_rpm_at_start", 17050.0)
        turbine = placeholder_turbine(
            eta=eta, free_rpm0=free, J=J, omega_max=w_max, p0_psig=t.get("start_psig"),
            nozzle_area=t["nozzle_mm2"] * 1e-6 if t.get("nozzle_mm2") else None,
            duration=cfg["run"]["duration_s"])
        note = (f"Turbine curves ASSUMED: placeholder at {100 * eta:.0f} % of isentropic air power, "
                f"{free:.0f} rpm free speed at start, {J * 1e3:g} g·m² rotor")
    elif src == "linear":
        free = t["free_rpm"]
        free = [f * RPM for f in free] if isinstance(free, list) else free * RPM
        turbine = LinearTurbine(t.get("t_s", [0.0]), t["stall_torque_Nm"], free, J, w_max)
        note = "Turbine curves: straight torque-speed line from the input file"
    elif src == "csv":
        turbine = MapTurbine.from_csv(os.path.join(cfg["_dir"], t["file"]), J, w_max)
        note = f"Turbine curves from {t['file']}"
    elif src == "python":
        # The drop-in slot: any function that takes this section and returns a Turbine.
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for folder in (root, cfg["_dir"]):
            if folder not in sys.path:
                sys.path.insert(0, folder)
        module, func = t["function"].split(":")
        turbine = getattr(importlib.import_module(module), func)(t)
        note = getattr(turbine, "note", f"Turbine curves from {t['function']}")
    elif src in ("turbine_map", "turbine_sizer"):
        # The real turbine (sizer/ at the repo root). Rotor inertia and speed limit come from
        # the turbine side unless inertia_gm2 / max_rpm are given here.
        from . import pipeline_turbine
        inertia = t["inertia_gm2"] * 1e-3 if t.get("inertia_gm2") is not None else None
        w_max = w_max if t.get("max_rpm") else None  # None = the turbine's own tip-speed limit
        if src == "turbine_map":   # read a finished turbine run
            turbine = pipeline_turbine.from_results(os.path.join(cfg["_dir"], t["folder"]), inertia, w_max)
        else:                      # run the turbine sizer now; keys with a dot change its inputs
            overrides = {k: v for k, v in t.items() if "." in k and v is not None and v != ""}
            turbine = pipeline_turbine.from_config(os.path.join(cfg["_dir"], t["config"]), overrides,
                                                   inertia, w_max)
        note = turbine.note
    else:
        raise ValueError("turbine.source must be placeholder, linear, csv, python, turbine_map "
                         "or turbine_sizer")
    return turbine, note


def build_generator(cfg):
    if cfg["generator"] not in BY_KEY:
        raise ValueError(f"generator must be one of {sorted(BY_KEY)}")
    return BY_KEY[cfg["generator"]]


def build_drivetrain(cfg):
    g = cfg["gearbox"]
    return Drivetrain(eta=g["efficiency"], J=g["inertia_gm2"] * 1e-3)


def build_limits(cfg):
    lim = cfg["limits"]
    return Limits(t_coupling=lim["coupling_torque_Nm"], fuse=lim["fuse_A"],
                  v_margin=lim["voltage_margin"], i_overload=lim["current_overload"])
