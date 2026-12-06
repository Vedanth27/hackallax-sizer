"""Full performance report for one turbine design (turbine side only).

performance_report(case) -> nested dict (saved as performance.json)
format_report(report)    -> human-readable text (printed + saved as performance.txt)

Sections: operating point, efficiencies, stations 0/1/2, loss breakdown,
geometry (incl. C-D nozzle), run-integrated performance, torque-speed map
snapshots and limit checks.
"""
from __future__ import annotations

import math

import numpy as np

from sizer.config import MM

RPM_TO_RAD = math.pi / 30.0


def _f(x):
    """numpy -> plain python for JSON."""
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def performance_report(case) -> dict:
    d, fl, cfg = case.design, case.fluids, case.cfg
    tc, lim = cfg["turbine"], cfg["turbine"]["limits"]
    m = case.map.metrics
    rep: dict = {"feasible": d.feasible, "message": d.message, "objective": case.objective,
                 "objective_energy_kJ": case.score_j / 1e3}

    # ---- run-integrated (needs only the shaft model) ----
    t = fl.time
    P_is = fl.isentropic_power()
    E_is = float(np.trapezoid(P_is, t))
    S, R = case.shaft.stall_torque, case.shaft.runaway_rpm

    def power_at(n):
        return np.maximum(S * (1 - n / np.where(R > 0, R, np.inf)), 0.0) * n * RPM_TO_RAD

    P_design = power_at(d.rpm)
    duration = float(cfg["run"]["duration_s"])
    air = float(fl.meta["air_used_kg"])
    rep["run"] = {
        "duration_s": duration,
        "energy_design_rpm_kJ": m["energy_design_rpm_j"] / 1e3,
        "energy_best_constant_rpm_kJ": m["energy_best_constant_rpm_j"] / 1e3,
        "best_constant_rpm": m["best_constant_rpm"],
        "energy_max_power_tracking_kJ": m["energy_max_power_tracking_j"] / 1e3,
        "isentropic_energy_available_kJ": E_is / 1e3,
        "run_efficiency_design_rpm": m["energy_design_rpm_j"] / E_is if E_is else 0.0,
        "avg_shaft_power_design_rpm_W": m["energy_design_rpm_j"] / duration,
        "shaft_power_design_rpm_start_W": float(P_design[0]),
        "shaft_power_design_rpm_end_W": float(P_design[-1]),
        "peak_power_W (max tracking)": m["peak_power_w"],
        "air_used_kg": air,
        "shaft_energy_per_kg_air_kJ": m["energy_design_rpm_j"] / 1e3 / air if air else 0.0,
        "tank_p_start_bar": fl.tank_pressure[0] / 1e5, "tank_p_end_bar": fl.tank_pressure[-1] / 1e5,
        "tank_T_end_K": fl.tank_temperature[-1],
        "nozzle_inlet_p_start_bar": fl.inlet_total_pressure[0] / 1e5,
        "nozzle_inlet_p_end_bar": fl.inlet_total_pressure[-1] / 1e5,
        "nozzle_inlet_T_end_K": fl.inlet_total_temperature[-1],
        "mdot_start_g_s": fl.mass_flow[0] * 1e3, "mdot_end_g_s": fl.mass_flow[-1] * 1e3,
    }
    # torque-speed line at a few times (what the generator side sees)
    snaps = sorted({0.0, float(tc["design_point_time_s"]), duration / 2, duration})
    rep["torque_speed_lines"] = [
        {"t_s": ts, "stall_torque_Nm": float(np.interp(ts, t, S)), "runaway_rpm": float(np.interp(ts, t, R)),
         "torque_at_design_rpm_Nm": case.shaft.torque(ts, d.rpm),
         "power_at_design_rpm_W": case.shaft.power(ts, d.rpm),
         "max_power_W": float(np.interp(ts, t, S * R / 4 * RPM_TO_RAD)),
         "rpm_at_max_power": float(np.interp(ts, t, R / 2))} for ts in snaps]

    if d.raw is None:                       # infeasible: no meanline result to report
        return rep

    r = d.raw.analysis_results_at_design_point
    lm = d.raw.loss_model_results_at_design_point or {}
    g = d.geometry
    dh_is = d.shaft_power / d.eta_ts / d.mdot if d.eta_ts else 0.0
    omega = d.rpm * RPM_TO_RAD
    rep["operating_point"] = {
        "design_point_time_s": float(tc["design_point_time_s"]),
        "rpm": d.rpm, "omega_rad_s": omega, "u_mean_m_s": d.u,
        "spouting_velocity_c0_m_s": math.sqrt(2 * dh_is), "u_over_c0": d.velocity_ratio,
        "p_t0_bar": d.p_t0 / 1e5, "T_t0_K": d.T_t0, "mdot_g_s": d.mdot * 1e3,
        "pressure_ratio_t0_over_p2": float(r["p_t0_over_p_2"]),
        "dh_isentropic_kJ_kg (real gas)": dh_is / 1e3,
        "isentropic_power_W": d.mdot * dh_is, "shaft_power_W": d.shaft_power,
        "shaft_torque_Nm": d.shaft_power / omega, "specific_work_kJ_kg": float(r["delta_h_t"]) / 1e3,
        "effective_cp_J_kgK": g["effective_cp"], "effective_gamma": float(r["gas"].gamma),
    }
    rep["efficiency"] = {
        "eta_ts": d.eta_ts, "eta_tt": float(r["eta_tt"]),
        "eta_poly_ts": float(r["eta_poly_ts"]), "eta_poly_tt": float(r["eta_poly_tt"]),
        "work_coefficient_psi_tt": float(r["psi_tt"]), "flow_coefficient_phi": g["flow_coefficient"],
        "reaction_R_h_tt": float(r["R_h_tt"]),
        "leaving_loss_frac (v2^2/2 / dh_is)": 0.5 * float(r["v_2"]) ** 2 / dh_is if dh_is else 0.0,
    }

    def station(i):
        keys = {"p_bar": (f"p_{i}", 1e-5), "p_t_bar": (f"p_t{i}", 1e-5), "T_K": (f"T_{i}", 1),
                "T_t_K": (f"T_t{i}", 1), "rho_kg_m3": (f"rho_{i}", 1), "v_m_s": (f"v_{i}", 1),
                "w_m_s": (f"w_{i}", 1), "M_abs": (f"M_s{i}", 1), "M_rel": (f"M_r{i}", 1),
                "M_axial": (f"M_ax_{i}", 1), "alpha_deg": (f"alpha_{i}_deg", 1), "beta_deg": (f"beta_{i}_deg", 1)}
        return {k: float(r[src]) * sc for k, (src, sc) in keys.items() if r.get(src) is not None}
    rep["stations"] = {"0 nozzle inlet": station(0), "1 nozzle exit / rotor inlet": station(1),
                       "2 rotor exit": station(2)}
    rep["stations"]["0 nozzle inlet"]["T_t_K"] = float(r["T_t0"])
    rep["stations"]["0 nozzle inlet"]["p_t_bar"] = float(r["p_t0"]) / 1e5

    # Exact energy balance from the station states (kJ/kg). For an impulse stage (p1 = p2 = ambient):
    #   dh_is(real) = under-expansion + stator (h1 - h1s) + rotor (h2 - h1) + leaving (v2^2/2) + work
    # Rotor dissipation h2 - h1 = (w1^2 - w2^2)/2 is the loss model's static rotor loss (RocketTurbines
    # delta_h_loss_rotor_sum_static); it is split below in proportion to the rotor zeta terms.
    # (RocketTurbines' delta_h_loss_rotor / _additional are relative-total-based measures and do NOT
    #  add up to the static enthalpy rise - listing them made the old balance miss by several kJ/kg.)
    k = 1e-3
    h_t0, h1, h1s, h2 = float(r["h_t0"]), float(r["h_1"]), float(r["h_1_ideal"]), float(r["h_2"])
    dh_meanline = h_t0 - h1s
    under = dh_is - dh_meanline if g.get("nozzle_type") == "converging" else 0.0
    rotor = h2 - h1
    work = d.shaft_power / d.mdot
    leaving = 0.5 * float(r["v_2"]) ** 2
    zr = {"aerodynamic (profile + secondary)": lm.get("zeta_aerodynamic_rotor", 0.0),
          "tip clearance": lm.get("zeta_clearance_rotor", 0.0),
          "partial admission": lm.get("zeta_admission", 0.0),
          "disk friction": lm.get("zeta_disk_friction", 0.0)}
    zsum = sum(zr.values()) or 1.0
    bal = {"available dh_is (real gas)": dh_is * k}
    if g.get("nozzle_type") == "converging":
        bal["- nozzle under-expansion"] = under * k
    bal["- stator loss (h1 - h1s)"] = (h1 - h1s) * k
    bal["- rotor dissipation (h2 - h1)"] = rotor * k
    for name, z in zr.items():
        bal[f"    of which {name} (zeta split)"] = rotor * z / zsum * k
    bal["- leaving loss (v2^2/2)"] = leaving * k
    bal["= shaft work"] = work * k
    bal["closure residual (should be ~0)"] = (dh_is - under - (h1 - h1s) - rotor - leaving - work) * k
    rep["energy_balance_kJ_kg"] = bal
    rep["loss_coefficients"] = {kk: _f(v) for kk, v in {
        "stator_aero_zeta": lm.get("zeta_aerodynamic_stator"), "rotor_aero_zeta": lm.get("zeta_aerodynamic_rotor"),
        "rotor_clearance_zeta": lm.get("zeta_clearance_rotor"), "partial_admission_zeta": lm.get("zeta_admission"),
        "disk_friction_zeta": lm.get("zeta_disk_friction"), "stator_profile_zeta": lm.get("zeta_p_stator"),
        "stator_secondary_zeta": lm.get("zeta_rest_stator"), "rotor_profile_zeta": lm.get("zeta_p_rotor"),
        "rotor_secondary_zeta": lm.get("zeta_rest_rotor"),
        "rotor_velocity_coefficient_w2/w1 (blade row)": g.get("relative_velocity_ratio"),
        "w2/w1 stage-average (incl. admission/disk losses)": g.get("relative_velocity_ratio_stage"),
        "pressure_reaction_R_p": g.get("pressure_reaction"),
        "enthalpy_reaction_R_h (negative = rotor dissipation)": float(r["R_h_tt"])}.items() if v is not None}

    from sizer.turbine.blading import blade_geometry
    bg = blade_geometry(d)
    rep["geometry_mm"] = {
        "D_mean": g["D_mean"] / MM, "D_tip (built)": g.get("D_tip_built", g["D_tip"]) / MM,
        "D_hub (built)": g.get("D_hub_built", g["D_hub"]) / MM,
        "blade_height (built, incl. overlap for the jet)": g.get("blade_height_built", g["blade_height"]) / MM,
        "blade_height (meanline = expanded jet)": g["blade_height"] / MM, "radial_clearance": d.raw.s_r / MM,
        "rotor_blades": int(d.raw.no_blades_rotor), "rotor_pitch": g["rotor_pitch"] / MM,
        "rotor_chord": g["rotor_chord"] / MM, "rotor_axial_width": g["rotor_width"] / MM,
        "rotor_inlet_metal_angle_deg": math.degrees(bg["beta1"]),
        "rotor_exit_metal_angle_deg": math.degrees(bg["beta2"]),
        "rotor_turning_deg (beta1 - beta2)": math.degrees(bg["beta1"] - bg["beta2"]),
        "rotor_passage_inlet pitch*cos(b1)-t": g["rotor_passage_inlet"] / MM,
        "rotor_passage_exit pitch*cos(b2)-t": g["rotor_passage_exit"] / MM,
        "rotor_passage_narrowest (blade outline)": g["rotor_passage_min"] / MM,
        "axial_gap_stator_rotor": g["axial_gap"] / MM,
        "nozzles": int(d.raw.no_blades_stator), "nozzle_pitch": g["stator_pitch"] / MM,
        "nozzle_angle_from_axial_deg": g["alpha1_deg"],
        "admission_fraction": float(d.raw.admission_fraction),
        "admitted_arc_deg": 360 * float(d.raw.admission_fraction),
        "nozzle_type": g.get("nozzle_type", "cd"),
        "nozzle_shape": g["nozzle_shape"],
        "nozzle_throat_width": g["nozzle_throat_width"] / MM, "nozzle_throat_height": g["nozzle_throat_height"] / MM,
        "nozzle_exit_width": g["nozzle_exit_width"] / MM, "nozzle_exit_height": g["nozzle_exit_height"] / MM,
        "nozzle_exit_footprint_on_rotor_face": g["nozzle_footprint"] / MM,
        "nozzle_area_ratio": bg["nozzle_area_ratio"],
        "nozzle_diverging_length (7 deg half angle)": bg["nozzle_diverging_length"] / MM,
        "total_throat_area_mm2": fl.nozzle_throat_area / MM**2,
    }
    if g.get("nozzle_type") == "converging":
        rep["converging_nozzle"] = {
            "throat_pressure_p_star_bar": g["nozzle_p_star"] / 1e5,
            "throat_velocity_v_star_m_s": g["nozzle_v_star"],
            "equivalent_jet_velocity_v_eff_m_s": g["nozzle_v_eff"],
            "ideal_fully_expanded_velocity_m_s": g["nozzle_v_full"],
            "underexpansion_energy_loss_frac": g["nozzle_underexpansion_loss"],
            "equivalent_inlet_total_pressure_bar": g["nozzle_p_t0_equivalent"] / 1e5,
            "note": "meanline is run at the equivalent inlet pressure; eta uses the real available energy",
        }
    rep["limits"] = {
        "tip_speed_m_s": {"value": g["tip_speed"], "max": float(lim["max_tip_speed_m_s"])},
        "tip_diameter_mm": {"value": g.get("D_tip_built", g["D_tip"]) / MM, "max": float(lim["max_tip_diameter_mm"])},
        "nozzle_throat_min_dim_mm": {"value": g["nozzle_throat_min_dim"] / MM, "min": float(lim["min_nozzle_throat_mm"])},
    }
    if lim.get("max_jet_height_over_blade") is not None and "jet_height_at_rotor" in g:
        rep["limits"]["jet_height_at_rotor_mm"] = {"value": g["jet_height_at_rotor"] / MM,
                                                   "max": float(lim["max_jet_height_over_blade"]) * g.get("blade_height_built", g["blade_height"]) / MM}
        rep["geometry_mm"]["jet_height_expanded"] = g["jet_height_expanded"] / MM
        rep["geometry_mm"]["jet_path_nozzle_to_rotor"] = g["jet_path_to_rotor"] / MM
    if lim.get("min_blade_height_mm") is not None:
        rep["limits"]["blade_height_mm"] = {"value": g.get("blade_height_built", g["blade_height"]) / MM, "min": float(lim["min_blade_height_mm"])}
    if lim.get("max_nozzle_angle_deg") is not None:
        rep["limits"]["nozzle_angle_deg"] = {"value": abs(g["alpha1_deg"]), "max": float(lim["max_nozzle_angle_deg"])}
    if lim.get("min_passage_mm") is not None:
        rep["limits"]["rotor_passage_mm"] = {"value": g["rotor_passage_min"] / MM, "min": float(lim["min_passage_mm"])}
    if lim.get("min_radial_clearance_mm") is not None:
        rep["limits"]["tip_clearance_mm"] = {"value": d.raw.s_r / MM, "min": float(lim["min_radial_clearance_mm"])}
    if lim.get("min_wall_mm") is not None:
        bl = cfg["turbine"]["blades"]
        rep["limits"]["blade_edge_mm"] = {"value": min(float(bl["trailing_edge_stator_mm"]),
                                                       float(bl["trailing_edge_rotor_mm"])),
                                          "min": float(lim["min_wall_mm"])}
    if lim.get("min_shroud_hoop_safety_factor") is not None and "shroud_hoop_safety_factor" in g:
        rep["limits"]["shroud_hoop_SF"] = {"value": g["shroud_hoop_safety_factor"],
                                           "min": float(lim["min_shroud_hoop_safety_factor"])}
        rep["geometry_mm"]["shroud_hoop_stress_MPa"] = g["shroud_hoop_stress"] / 1e6
    for v in rep["limits"].values():
        # same 0.1 % tolerance as the feasibility check in design.py
        v["ok"] = v["value"] <= v["max"] * 1.001 if "max" in v else v["value"] >= v["min"] * 0.999
    warnings = []
    if g.get("roughness_beyond_chart"):
        warnings.append(f"rotor roughness k_s/chord = {g['ks_over_chord_rotor']:.2e} is past Traupel's chart "
                        f"(2e-3): the roughness loss factor is held at its chart maximum, so a rougher surface "
                        f"is not penalised further (k_s = {g['sand_grain_roughness'] * 1e6:.0f} um)")
    phi_n = cfg["turbine"]["blades"].get("nozzle_velocity_coefficient")
    if phi_n is not None:
        warnings.append(f"nozzle loss from turbine.blades.nozzle_velocity_coefficient = {float(phi_n):g} "
                        f"(zeta = {1 - float(phi_n) ** 2:.4f}), not the Traupel vane correlation")
    rep["warnings"] = warnings
    return _clean(rep)


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return _f(x)


def format_report(rep: dict) -> str:
    def fmt(v):
        if isinstance(v, bool) or v is None:
            return str(v)
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    lines = [f"=== Turbine performance report ===",
             f"feasible: {rep['feasible']}  ({rep['message']})",
             f"objective ({rep['objective']}): {rep['objective_energy_kJ']:.3f} kJ"]
    for section in ("operating_point", "efficiency", "converging_nozzle", "energy_balance_kJ_kg",
                    "loss_coefficients", "geometry_mm", "run"):
        if section not in rep:
            continue
        lines.append(f"\n--- {section} ---")
        w = max(len(k) for k in rep[section])
        lines += [f"  {k:<{w}}  {fmt(v)}" for k, v in rep[section].items()]
    if "stations" in rep:
        lines.append("\n--- stations ---")
        names = list(rep["stations"])
        keys = list(dict.fromkeys(k for s in rep["stations"].values() for k in s))
        lines.append("  " + f"{'':<10}" + "".join(f"{n[:22]:>24}" for n in names))
        for k in keys:
            lines.append("  " + f"{k:<10}" + "".join(f"{fmt(rep['stations'][n].get(k, '')):>24}" for n in names))
    lines.append("\n--- torque-speed line (generator side) ---")
    lines.append(f"  {'t [s]':>6} {'stall [Nm]':>11} {'runaway rpm':>12} {'T@design':>9} {'P@design W':>11} "
                 f"{'Pmax W':>8} {'rpm@Pmax':>9}")
    for s in rep["torque_speed_lines"]:
        lines.append(f"  {s['t_s']:6.1f} {s['stall_torque_Nm']:11.4f} {s['runaway_rpm']:12.0f} "
                     f"{s['torque_at_design_rpm_Nm']:9.4f} {s['power_at_design_rpm_W']:11.1f} "
                     f"{s['max_power_W']:8.1f} {s['rpm_at_max_power']:9.0f}")
    if rep.get("warnings"):
        lines.append("\n--- model notes ---")
        lines += [f"  * {w}" for w in rep["warnings"]]
    if "limits" in rep:
        lines.append("\n--- limits ---")
        for k, v in rep["limits"].items():
            bound = f"<= {v['max']:g}" if "max" in v else f">= {v['min']:g}"
            lines.append(f"  {k:<26} {v['value']:10.4g}  {bound:<10} {'OK' if v['ok'] else 'VIOLATED'}")
    return "\n".join(lines)
