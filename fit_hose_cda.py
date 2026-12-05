"""Fit the hose CdA from a regulated tank blowdown and compare FullFlow to the data.

Test rig: tank -> regulator -> plastic hose -> atmosphere.
Uses measured tank pressure, tank gas temperature and regulator outlet pressure.

    python fit_hose_cda.py                   # uses test_data.regulated_blowdown in config.yaml
    python fit_hose_cda.py --set test_data.regulated_blowdown.regulator_gauge=level
    python fit_hose_cda.py --write           # also make the calibrated model the turbine-run baseline
                                             # (fluids.supply_line.cda, fluids.regulator, fluids.tanks.wall_heat)

Outputs results/hose_cda_fit/{hose_cda_fit.png, hose_cda_fit_mass.png, summary.json}.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from sizer.config import MM, PSI, load_config, parse_cli_value
from sizer.fluids.regulated_fit import (G_PER_S, fit_hose_cda, load_regulated_csv, real_pressure, run_fullflow,
                                        segment_flow, setup_from_cfg, tank_mass_data)

# Reference categorical palette (validated on adjacent pairs): blue, orange, aqua.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(plt):
    plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 9, "legend.frameon": False})


def heat_label(model: str, heat: dict) -> str:
    if model == "power":
        return f"q = {heat['power_c']:.1f}·ΔT^{heat['power_n']:.2f} W"
    if model == "natural":
        return f"natural convection h × {heat['h_scale']:.2f}"
    return f"hA = {heat['hA']:.1f} W/K"


def plot(data, s, fit, alt_name, alt_trace, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    g = lambda p: (np.asarray(p) - s.p_amb) / PSI  # noqa: E731
    tr = fit.trace
    lab_ff = f"FullFlow ({s.gauge_mode} gauge fit)"
    lab_alt = f"FullFlow ({alt_name.replace('regulator_gauge_', '')} gauge fit)"

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    a = ax[0, 0]
    a.plot(data.t_tank, g(data.p_tank), "o", ms=3.5, color=BLUE, alpha=0.6, mec="none", label="gauge readings")
    a.plot(tr.time, g(tr.tank_pressure), lw=2, color=ORANGE, label=lab_ff)
    a.set(xlabel="time [s]", ylabel="tank pressure [psig]",
          title=f"Tank pressure  —  fitted hose CdA = {fit.cda_mm2:.3f} ± {fit.sigmas['cda_mm2']:.3f} mm²")
    a.legend(loc="upper right")

    a = ax[0, 1]
    a.plot(data.t_temp, data.T_tank - 273.15, "o", ms=3, color=BLUE, alpha=0.6, mec="none", label="measured")
    a.plot(tr.time, tr.tank_temperature - 273.15, lw=2, color=ORANGE,
           label=f"FullFlow (wall heat {heat_label(s.heat_model, fit.heat)})")
    a.set(xlabel="time [s]", ylabel="tank gas temperature [°C]", title="Tank gas temperature")
    a.legend(loc="upper right")

    a = ax[1, 0]
    a.plot(data.t_reg, g(data.p_reg), "s", ms=3.5, color=BLUE, alpha=0.6, mec="none", label="gauge readings")
    a.plot(tr.time, g(tr.meta["regulator_outlet_pressure"]), lw=2, color=ORANGE, label=lab_ff)
    a.plot(alt_trace.time, g(alt_trace.meta["regulator_outlet_pressure"]), lw=2, ls="--", color=AQUA, label=lab_alt)
    a.set(xlabel="time [s]", ylabel="regulator outlet [psig]", title="Regulator outlet pressure")
    a.legend(loc="upper right")

    a = ax[1, 1]
    m_data = tank_mass_data(data, s)
    tc, md, md_sig = segment_flow(data.t_tank, m_data, 11.0)
    a.errorbar(tc, md / G_PER_S, yerr=md_sig / G_PER_S, fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.5,
               capsize=3, label="from measured p, T  (−dm/dt per ~11 s segment, ±1σ)")
    a.plot(tr.time, tr.mass_flow / G_PER_S, lw=2, color=ORANGE, label=lab_ff)
    a.plot(alt_trace.time, alt_trace.mass_flow / G_PER_S, lw=2, ls="--", color=AQUA, label=lab_alt)
    a.set(xlabel="time [s]", ylabel="hose mass flow [g/s]", title="Hose mass flow", ylim=(0, None))
    a.legend(loc="lower left")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "hose_cda_fit.png", dpi=130)

    fig2, bx = plt.subplots(1, 3, figsize=(16, 4))
    b = bx[0]
    b.plot(data.t_tank, m_data, "o", ms=3.5, color=BLUE, alpha=0.6, mec="none", label="from measured p, T")
    b.plot(tr.time, fit.m0 - cumulative_trapezoid(tr.mass_flow, tr.time, initial=0.0), lw=2, color=ORANGE,
           label=lab_ff)
    b.set(xlabel="time [s]", ylabel="air in tank [kg]", title="Tank air mass (real-gas density × volume)")
    b.legend(loc="upper right")
    b = bx[1]
    b.axhline(0, color=INK2, lw=0.8)
    b.plot(data.t_temp, np.interp(data.t_temp, tr.time, tr.tank_temperature) - data.T_tank, "o", ms=3, color=BLUE,
           mec="none")
    b.set(xlabel="time [s]", ylabel="FullFlow − measured [K]", title="Tank temperature residual")
    b = bx[2]
    b.plot(tr.time, tr.meta.get("wall_heat_rate_w", np.zeros_like(tr.time)), lw=2, color=ORANGE)
    b.set(xlabel="time [s]", ylabel="heat into gas [W]", title="Wall heat rate (FullFlow, calibrated to measured T)")
    fig2.tight_layout()
    fig2.savefig(out / "hose_cda_fit_mass.png", dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--write", action="store_true",
                    help="write the calibrated supply line, regulator and wall heat into the fluids: block")
    args = ap.parse_args()
    overrides = {k.strip(): parse_cli_value(v) for k, _, v in (s.partition("=") for s in args.set)}
    cfg = load_config(args.config, overrides)
    p_amb = float(cfg["ambient"]["pressure_pa"])

    data = load_regulated_csv(cfg["test_data"]["regulated_blowdown"], p_amb)
    s = setup_from_cfg(cfg, data)
    fit = fit_hose_cda(data, s)
    alt_name = next(k for k in fit.alternatives if k.startswith("regulator_gauge_"))
    alt = fit.alternatives[alt_name]
    print(f"FullFlow run for the alternative ({alt_name}) ...")
    alt_trace = run_fullflow(alt["cda"], alt["reg"], real_pressure(alt["m0"] / s.volume, s.T0), s, fit.heat)

    tr, r = fit.trace, fit.regulator

    def rms(t, y, tm, ym):
        return float(np.sqrt(np.mean((np.interp(t, tm, ym) - y) ** 2)))

    def reg_block(reg, cda):
        return {"hose_cda_mm2": cda / MM**2, "setpoint_psig_at_reference": (reg.setpoint - p_amb) / PSI,
                "reference_inlet_psig": (reg.reference_inlet - p_amb) / PSI,
                "inlet_sensitivity": reg.inlet_sensitivity, "droop_psi_per_g_s": reg.droop / PSI * G_PER_S}

    summary = {
        "hose_cda_mm2": fit.cda_mm2, "hose_cda_1sigma_mm2": fit.sigmas["cda_mm2"],
        "equivalent_orifice_diameter_mm": float(np.sqrt(4 * fit.cda_m2 / np.pi) / MM),
        "equivalent_cv": fit.cda_mm2 / 18.0,
        "regulator_gauge_mode": s.gauge_mode,
        "regulator": reg_block(r, fit.cda_m2),
        "stage1_values": fit.values, "stage1_1sigma": fit.sigmas,
        "initial_tank_pressure_psig": (fit.p0 - p_amb) / PSI, "initial_gas_T_C": s.T0 - 273.15,
        "wall_heat_model": s.heat_model, "wall_heat": fit.heat, "wall_heat_ode_twin": fit.heat_ode,
        "fullflow_rms": {
            "tank_pressure_psi": rms(data.t_tank, data.p_tank, tr.time, tr.tank_pressure) / PSI,
            "tank_temperature_K": rms(data.t_temp, data.T_tank, tr.time, tr.tank_temperature),
            "regulator_outlet_psi": rms(data.t_reg, data.p_reg, tr.time, tr.meta["regulator_outlet_pressure"]) / PSI},
        "alternatives": {k: {**reg_block(a["reg"], a["cda"]), "mass_rms_g": a["mass_rms"] * 1e3,
                             "gauge_rms_psi": a["reg_rms"] / PSI} for k, a in fit.alternatives.items()},
        "fullflow_mass_flow_g_s": {"start": float(tr.mass_flow[0] / G_PER_S), "end": float(tr.mass_flow[-1] / G_PER_S)},
        "air_used_kg": tr.meta["air_used_kg"],
    }
    print("\n=== Hose CdA fit (tank -> regulator -> hose), measured p and T ===")
    print(json.dumps(summary, indent=2, default=float))

    out = Path(cfg["run"]["output_dir"]) / "hose_cda_fit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    plot(data, s, fit, alt_name, alt_trace, out)
    print(f"\nPlots -> {out / 'hose_cda_fit.png'}, {out / 'hose_cda_fit_mass.png'}")
    if args.write:
        write_baseline(args.config, cfg, s, fit)


# -----------------------------------------------------------------------------
# --write: calibrated model -> turbine-run baseline in config.yaml (comments preserved)
# -----------------------------------------------------------------------------
def set_yaml_value(text: str, dotted: str, value: str) -> str:
    """Replace the scalar at a dotted key path in block-style YAML, keeping comments and layout."""
    lines = text.splitlines(keepends=True)
    start, end, parent_indent = 0, len(lines), -1
    parts = dotted.split(".")
    for depth, key in enumerate(parts):
        found = None
        child_indent = None
        for i in range(start, end):
            body = lines[i].lstrip(" ")
            if not body.strip() or body.startswith("#"):
                continue
            ind = len(lines[i]) - len(body)
            if ind <= parent_indent:
                end = i
                break
            child_indent = ind if child_indent is None else child_indent
            if ind == child_indent and re.match(rf"{re.escape(key)}\s*:", body):
                found = i
                break
        if found is None:
            raise KeyError(f"{dotted}: '{key}' not found in config")
        parent_indent = len(lines[found]) - len(lines[found].lstrip(" "))
        start = found + 1
        if depth == len(parts) - 1:
            m = re.match(r"^(\s*[^:#]+:[ \t]*)([^#\n]*?)([ \t]*(#.*)?)(\r?\n?)$", lines[found])
            pad = m.group(3) if m.group(3).strip() else ""
            if pad and len(value) < len(m.group(2)):
                pad = " " * (len(m.group(2)) - len(value)) + pad
            lines[found] = f"{m.group(1)}{value}{pad}{m.group(5)}"
    return "".join(lines)


def write_baseline(config_path: str, cfg: dict, s, fit) -> None:
    """Make the calibrated blowdown model the baseline for turbine runs."""
    n_test = int(cfg["test_data"]["regulated_blowdown"]["tank_count"])
    r = fit.regulator
    p_amb = s.p_amb
    values = {
        "fluids.supply_line.model": "cda",
        "fluids.supply_line.cda.cda_mm2": f"{fit.cda_mm2:.3f}",
        "fluids.regulator.enabled": "true",
        "fluids.regulator.reference_inlet_psig": f"{(r.reference_inlet - p_amb) / PSI:.1f}",
        "fluids.regulator.inlet_sensitivity": f"{r.inlet_sensitivity:.4f}",
        "fluids.regulator.droop_psi_per_g_s": f"{r.droop / PSI * G_PER_S:.4f}",
        "fluids.regulator.dropout_dp_psi": f"{r.dropout_dp / PSI:.2f}",
        "fluids.tanks.wall_heat.model": s.heat_model,
    }
    # The setpoint is a rules requirement (fluids.regulator.setpoint_psig); only its non-idealities are fitted.
    if s.heat_model == "power":
        values["fluids.tanks.wall_heat.power_c_each"] = f"{fit.heat['power_c'] / n_test:.3f}"
        values["fluids.tanks.wall_heat.power_n"] = f"{fit.heat['power_n']:.4f}"
    elif s.heat_model == "natural":
        values["fluids.tanks.wall_heat.natural_h_scale"] = f"{fit.heat['h_scale']:.4f}"
        values["fluids.tanks.wall_heat.wall_area_m2_each"] = f"{s.wall_area / n_test:.3f}"
    else:
        values["fluids.tanks.wall_hA_w_per_k_each"] = f"{fit.heat['hA'] / n_test:.3f}"
    text = Path(config_path).read_text(encoding="utf-8")
    for k, v in values.items():
        text = set_yaml_value(text, k, v)
    Path(config_path).write_text(text, encoding="utf-8")
    print(f"\nWrote calibrated baseline into {config_path}:")
    for k, v in values.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
