"""Drivetrain model: gearbox + brushed PM DC generator + one load resistor.

This is the generator side (generator_sizer/gensizer) run inside the pipeline.
The turbine's torque-speed lines go in, the scored electrical power comes out,
all on the shared 10 Hz grid.

Spin-up, on the generator shaft (w = generator speed, N = gear ratio):

    (J_gen + J_turbine * N^2) * dw/dt = eta_gb * N * T_turbine(t, N*w) - T_gen(w)

Generator into a resistor R:

    E = Ke * w                    back-EMF
    I = max(0, E - V_brush) / (R_armature + R)
    T_gen = Ke * I + T_drag(w)    T_drag = drag_torque + drag_slope * w
    P_load = I^2 * R = V^2 / R    <- the score

Every input is read from `drivetrain:` in config.yaml. `gear_ratio: auto` picks
the ratio with the most 30 s energy inside the limits.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from sizer.interfaces import DrivetrainResult, TurbineShaftModel

_GENSIZER = Path(__file__).resolve().parents[2] / "generator_sizer"
if str(_GENSIZER) not in sys.path:
    sys.path.append(str(_GENSIZER))

from gensizer import RPM, Drivetrain, Generator, Limits, LinearTurbine  # noqa: E402
from gensizer.optimize import best_ratio, evaluate as simulate_design, startup_torque  # noqa: E402

SUBSTEPS = 20  # integration steps per 10 Hz output sample


def build_generator(key: str, spec: dict) -> Generator:
    """Generator constants from one entry of drivetrain.generators (torque constant = Ke in SI)."""
    ke = float(spec["ke_v_per_krpm"]) / 1000.0  # V per rpm
    return Generator(
        name=key, kv=ke, kt=ke * 60.0 / (2.0 * np.pi), rw=float(spec["armature_ohm"]),
        t_nl=float(spec["drag_torque_nm"]), i_cont=float(spec["max_current_a"]),
        v_rated=float(spec["rated_voltage_v"]), J=float(spec["inertia_kg_m2"]),
        v_brush=float(spec["brush_drop_v"]), t_nl_slope=float(spec["drag_slope_nm_s_per_rad"]),
        short=key)


def build_turbine(shaft: TurbineShaftModel, max_rpm: float | None = None) -> LinearTurbine:
    """The shaft model's torque lines as a gensizer turbine (speeds in rad/s).
    max_rpm is the turbine speed limit (bearings); None = no limit."""
    runaway = np.asarray(shaft.runaway_rpm, float)
    stall = np.where(runaway > 0, np.asarray(shaft.stall_torque, float), 0.0)
    omega_max = np.inf if max_rpm is None else float(max_rpm) * RPM
    return LinearTurbine(shaft.time, stall, runaway * RPM, shaft.rotor_inertia, omega_max)


def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult:
    dc = cfg["drivetrain"]
    gen = build_generator(dc["generator"], dc["generators"][dc["generator"]])
    gearbox = Drivetrain(eta=float(dc["gearbox_efficiency"]))
    lim = dc["limits"]
    limits = Limits(t_coupling=float(lim["coupling_torque_nm"]), fuse=float(lim["fuse_a"]))
    R = float(dc["load_resistance_ohm"])
    turbine = build_turbine(shaft, lim.get("turbine_max_rpm"))
    dt = float(shaft.time[1] - shaft.time[0]) / SUBSTEPS
    sim = dict(dt=dt, duration=float(shaft.duration))

    auto = str(dc["gear_ratio"]).lower() == "auto"
    if auto:
        lo, hi = (float(v) for v in dc["gear_ratio_range"])
        N = best_ratio(turbine, gen, R, gearbox, limits, (lo, hi), dt=2 * dt, duration=sim["duration"])
    else:
        N = float(dc["gear_ratio"])

    design, res = simulate_design(turbine, gen, R, N, gearbox, limits, traces=True, **sim)
    tr = {k: np.asarray(v)[::SUBSTEPS] for k, v in res.traces.items()}
    if tr["t"].size != shaft.time.size:
        raise ValueError("drivetrain: shaft.time does not span 0 .. duration on a uniform grid")

    start = max(startup_torque(turbine, gen, R, N, gearbox), design.t_coupling_peak)
    i_limit = min(limits.fuse, gen.i_cont)
    max_rpm = None if np.isinf(turbine.omega_max) else turbine.omega_max / RPM
    report = (
        f"  {gen.name}, {R:g} ohm, gear {N:.2f}:1{' (auto)' if auto else ''}, "
        f"gearbox efficiency {gearbox.eta:g}\n"
        f"  peaks: {design.v_peak:.0f} V, {design.i_peak:.1f} A (limit {i_limit:g} A), "
        f"generator {design.rpm_gen_peak:.0f} rpm, back-EMF {float(res.emf_peak):.0f} V "
        f"(rated {gen.v_rated:g} V)\n"
        f"  torque at the generator input: {design.t_coupling_peak:.1f} N m peak, "
        f"{start:.1f} N m worst-case start-up (limit {limits.t_coupling:g} N m)\n"
        f"  turbine speed: {design.rpm_turb_peak:.0f} rpm peak"
        f"{'' if max_rpm is None else f' (limit {max_rpm:.0f} rpm)'}\n"
        f"  losses: gearbox {design.losses['gearbox'] / 1e3:.2f} kJ, generator drag "
        f"{design.losses['no_load'] / 1e3:.2f} kJ, brushes {design.losses['brush'] / 1e3:.2f} kJ, "
        f"winding {design.losses['copper'] / 1e3:.2f} kJ, left spinning {design.ke_end / 1e3:.2f} kJ\n"
        f"  limits: {'ok' if design.feasible else 'BROKEN: ' + ', '.join(design.violated)}"
        f"{'' if start <= limits.t_coupling else '; worst-case start-up torque is over the limit'}")

    return DrivetrainResult(
        time=shaft.time, turbine_rpm=tr["rpm_turb"], shaft_power=tr["T_turbine"] * tr["rpm_turb"] * RPM,
        electrical_power=tr["P_load"], energy_j=design.energy,
        average_power_w=design.energy / shaft.duration, peak_1s_power_w=design.peak_1s,
        extra={"current_a": tr["I"], "load_voltage_v": tr["V"], "generator_rpm": tr["rpm_gen"],
               "coupling_torque_nm": tr["T_coupling"],
               "gear_ratio": N, "gear_ratio_auto": auto, "generator": gen.name, "load_resistance_ohm": R,
               "max_current_a": design.i_peak, "current_limit_a": i_limit,
               "over_current": design.i_peak > i_limit,
               "peak_voltage_v": design.v_peak, "peak_back_emf_v": float(res.emf_peak),
               "rated_voltage_v": gen.v_rated,
               "peak_coupling_torque_nm": design.t_coupling_peak,
               "peak_turbine_rpm": design.rpm_turb_peak, "turbine_max_rpm": max_rpm,
               "startup_torque_worst_case_nm": start, "coupling_torque_limit_nm": limits.t_coupling,
               "limits_ok": design.feasible, "limits_broken": design.violated,
               "losses_j": dict(design.losses), "kinetic_energy_left_j": design.ke_end,
               "report": report})
