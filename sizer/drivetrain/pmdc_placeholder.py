"""PLACEHOLDER drivetrain: ideal-ish gearbox + brushed PMDC generator + resistor.

Meant to be replaced by the drivetrain owner. It exists so the full pipeline
runs end to end and the turbine sees a realistic load line.

Shaft dynamics (turbine side):
    J_eff * dw/dt = T_turb(t, w) - T_gen / (N * eta_gb)
    J_eff = J_rotor + J_gen / N^2,   w_gen = w / N
Generator:
    E = Ke * w_gen,  I = E / (R_a + R_load),  T_gen = Ke * I,  P_load = I^2 * R_load
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

from sizer.interfaces import DrivetrainResult, TurbineShaftModel, rolling_peak

RPM = 30.0 / math.pi  # rad/s -> rpm


def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult:
    dc = cfg["drivetrain"]
    gen = dc["generators"][dc["generator"]]
    N = float(dc["gear_ratio"])
    eta = float(dc["gearbox_efficiency"])
    R_load = float(dc["load_resistance_ohm"])
    R_a = float(gen["armature_ohm"])
    Ke = float(gen["ke_v_per_krpm"]) / (1000.0 / RPM)  # V/(rad/s) == N*m/A
    J = shaft.rotor_inertia + float(gen["inertia_kg_m2"]) / N**2

    def rhs(t, y):
        w = max(y[0], 0.0)
        current = Ke * (w / N) / (R_a + R_load)
        load_torque = Ke * current / (N * eta)
        return [(shaft.torque(t, w * RPM) - load_torque) / J]

    # Outputs on the shared grid (shaft.time, 10 Hz); the integrator steps internally as needed.
    t_eval = shaft.time
    sol = solve_ivp(rhs, (0.0, shaft.duration), [0.0], t_eval=t_eval, method="LSODA", max_step=0.05)
    w = np.maximum(sol.y[0], 0.0)
    rpm = w * RPM
    current = Ke * (w / N) / (R_a + R_load)
    p_elec = current**2 * R_load
    p_shaft = np.array([shaft.torque(t, r) for t, r in zip(sol.t, rpm)]) * w

    energy = float(np.trapezoid(p_elec, sol.t))
    return DrivetrainResult(
        time=sol.t, turbine_rpm=rpm, shaft_power=p_shaft, electrical_power=p_elec, energy_j=energy,
        average_power_w=energy / shaft.duration, peak_1s_power_w=rolling_peak(sol.t, p_elec),
        extra={"current_a": current, "load_voltage_v": current * R_load, "generator_rpm": rpm / N,
               "max_current_a": float(current.max()), "current_limit_a": float(gen["max_current_a"]),
               "over_current": bool(current.max() > float(gen["max_current_a"]))})
