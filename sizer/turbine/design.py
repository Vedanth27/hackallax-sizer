"""Design-point sizing with RocketTurbines Turbine1D.

Turbine1D is an inverse-design code: you give it the shaft power and it returns
the exit pressure. We want the exit static pressure to equal ambient, so we
wrap it in a 1-D root find on shaft power. Blade speed is fixed by the chosen
rpm and mean diameter, so the work coefficient follows as psi = (P/mdot)/u^2.
"""
from __future__ import annotations

import math
import warnings
from functools import lru_cache

import numpy as np

from sizer.config import MM, UM
from sizer.interfaces import FluidsTrace, TurbineDesign

AIR_SPECIES = (("Nitrogen", "Oxygen", "Argon"), (0.7553, 0.2314, 0.0133), ("N2", "O2", "Ar"))


@lru_cache(maxsize=4)
def _gas(p_max: float):
    from RocketTurbines.IdealGas import IdealGas
    species, fractions, cea = AIR_SPECIES
    return IdealGas(T_max=320.0, T_min=100.0, species=list(species), mass_fractions=list(fractions),
                    cea_species=list(cea), P_max=p_max, P_min=1e5)


@lru_cache(maxsize=4)
def _loss_model(rotor_type: str, extrapolation: str):
    from RocketTurbines.TraupelLossModel import TraupelLossModel
    return TraupelLossModel(extrapolation_method=extrapolation, rotor=rotor_type)


def _infeasible(msg: str, rpm: float, state: dict, u: float, c0: float) -> TurbineDesign:
    return TurbineDesign(feasible=False, message=msg, rpm=rpm, shaft_power=0.0, mdot=state["mdot"],
                         p_t0=state["p_t0"], T_t0=state["T_t0"], eta_ts=0.0, eta_tt=0.0, u=u,
                         velocity_ratio=u / c0 if c0 else 0.0, v1=0.0, alpha1=0.0)


def design_turbine(cfg: dict, trace: FluidsTrace) -> TurbineDesign:
    from RocketTurbines.Turbine1D import Turbine1D

    tc = cfg["turbine"]
    bl = tc["blades"]
    lim = tc["limits"]
    p_amb = trace.ambient_pressure

    state = trace.at(float(tc["design_point_time_s"]))
    p_t0, T_t0, mdot = state["p_t0"], state["T_t0"], state["mdot"]
    rpm = float(tc["rpm"])
    D = float(tc["mean_diameter_mm"]) * MM
    u = math.pi * D * rpm / 60.0

    g, cp = trace.gamma, trace.cp
    dh_is = cp * T_t0 * (1 - (p_amb / p_t0) ** ((g - 1) / g))
    c0 = math.sqrt(2 * dh_is)
    P_is = mdot * dh_is

    gas = _gas(max(2e6, 1.2 * p_t0))
    loss_model = _loss_model(tc["loss_model"]["rotor_type"], tc["loss_model"]["extrapolation"])

    fixed = dict(
        gas=gas, flow_coefficient=float(tc["flow_coefficient"]), reaction_isentropic_tt=float(tc["reaction"]),
        RPM=rpm, mdot=mdot, T_t0=T_t0, p_t0=p_t0,
        radial_clearance=float(bl["radial_clearance_mm"]) * MM,
        no_blades_stator=int(cfg["fluids"]["nozzles"]["count"]), no_blades_rotor=int(bl["rotor_count"]),
        chord_over_pitch_stator=float(bl["chord_over_pitch_stator"]),
        chord_over_pitch_rotor=float(bl["chord_over_pitch_rotor"]),
        t_TE_stator=float(bl["trailing_edge_stator_mm"]) * MM, t_TE_rotor=float(bl["trailing_edge_rotor_mm"]) * MM,
        Ra_roughness=float(bl["roughness_ra_um"]) * UM, loss_model=loss_model,
        admission_fraction=float(tc["admission_fraction"]),
        partial_admission_rotor=str(bl["partial_admission_rotor"]),
        delta_s_estimate=[60.0, 40.0, 40.0])

    def size(P: float):
        t = Turbine1D()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t.size_turbine(work_coefficient_tt=(P / mdot) / u**2, shaft_power=P, **fixed)
        return t, t.analysis_results_at_design_point["p_2"] - p_amb

    # Scan shaft power for a bracket where exit pressure crosses ambient.
    samples = []
    for frac in np.linspace(0.05, 0.95, 19):
        try:
            t, res = size(frac * P_is)
            samples.append((frac * P_is, res, t))
        except Exception as exc:  # noqa: BLE001 - any RocketTurbines failure = infeasible point
            samples.append((frac * P_is, None, str(exc)))

    bracket = None
    for (Pa, ra, _), (Pb, rb, tb) in zip(samples, samples[1:]):
        if ra is not None and rb is not None and ra > 0 >= rb:
            bracket = (Pa, ra, Pb, rb, tb)
            break
    if bracket is None:
        errors = {s[2] for s in samples if s[1] is None}
        ok = [s for s in samples if s[1] is not None]
        hint = f"p2-p_amb range {min(s[1] for s in ok):.0f}..{max(s[1] for s in ok):.0f} Pa" if ok else ""
        return _infeasible(f"no ambient-exit design found. {hint} errors: {sorted(errors)[:2]}", rpm, state, u, c0)

    # Bisection (robust to the solver occasionally failing inside the bracket).
    Pa, ra, Pb, rb, best = bracket
    for _ in range(40):
        Pm = 0.5 * (Pa + Pb)
        try:
            tm, rm = size(Pm)
        except Exception:  # noqa: BLE001
            break
        best = tm
        if abs(rm) < 1e-4 * p_amb:
            break
        if rm > 0:
            Pa = Pm
        else:
            Pb = Pm

    t = best
    r = t.analysis_results_at_design_point
    geometry = dict(D_mean=t.D_mean, D_tip=t.D_tip, D_hub=t.D_hub, D_euler=t.D_Euler, blade_height=t.l_rotor,
                    rotor_chord=t.c_rotor, rotor_pitch=t.p_rotor, rotor_width=t.width_rotor,
                    stator_chord=t.c_stator, stator_pitch=t.p_stator, axial_gap=t.s_ax,
                    tip_speed=math.pi * t.D_tip * rpm / 60.0, stator_exit_mach=r["M_s1"],
                    nozzle_throat_area=trace.nozzle_throat_area)
    losses = {}
    for source in (r, t.blade_row_results_at_design_point or {}):
        for k, v in source.items():
            if k.startswith("zeta") and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                losses[k] = float(v)

    problems = []
    if geometry["tip_speed"] > float(lim["max_tip_speed_m_s"]):
        problems.append(f"tip speed {geometry['tip_speed']:.0f} m/s > limit")
    if geometry["blade_height"] < float(lim["min_blade_height_mm"]) * MM:
        problems.append(f"blade height {geometry['blade_height'] / MM:.2f} mm < limit")
    if geometry["D_tip"] > float(lim["max_tip_diameter_mm"]) * MM:
        problems.append(f"tip diameter {geometry['D_tip'] / MM:.0f} mm > limit")
    exit_err = abs(r["p_2"] - p_amb) / p_amb
    if exit_err > 0.02:
        problems.append(f"exit pressure off ambient by {100 * exit_err:.1f}%")

    return TurbineDesign(
        feasible=not problems, message="; ".join(problems) or "ok", rpm=rpm,
        shaft_power=float(r["P_shaft"]), mdot=mdot, p_t0=p_t0, T_t0=T_t0,
        eta_ts=float(r["eta_ts"]), eta_tt=float(r["eta_tt"]), u=float(r["u"]), velocity_ratio=float(r["u"]) / c0,
        v1=float(r["v_1"]), alpha1=float(r["alpha_1"]), geometry=geometry, losses=losses, raw=t)
