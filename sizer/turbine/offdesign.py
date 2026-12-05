"""Off-design shaft model: torque vs (time, rpm) across the blowdown.

RocketTurbines has no off-design analysis, so we use the impulse-stage Euler
work equation anchored to the RocketTurbines design point:

    w(u, t) = K * u * (c_u1(t) - u)          specific work [J/kg]
    torque  = mdot(t) * K * r * (c_u1(t) - u)

c_u1 = v1*sin(alpha1) is the nozzle-exit tangential velocity; it scales with
the isentropic spouting velocity c0(t) as the inlet pressure decays. K lumps
rotor velocity loss, partial-admission, clearance and disk-friction losses and
is calibrated so w matches RocketTurbines exactly at the design point.
Torque falls linearly with speed (stall torque at 0 rpm, runaway at u = c_u1).
"""
from __future__ import annotations

import math

import numpy as np

from sizer.config import MM
from sizer.interfaces import FluidsTrace, TurbineDesign, TurbineShaftModel


def spouting_velocity(trace: FluidsTrace) -> np.ndarray:
    g = trace.gamma
    dh = trace.cp * trace.inlet_total_temperature * (
        1 - (trace.ambient_pressure / trace.inlet_total_pressure) ** ((g - 1) / g))
    return np.sqrt(2 * np.maximum(dh, 0.0))


def build_shaft_model(cfg: dict, trace: FluidsTrace, design: TurbineDesign) -> TurbineShaftModel:
    tc = cfg["turbine"]
    model = tc["offdesign"]["model"]
    if model != "euler_impulse":
        raise ValueError(f"Unknown turbine.offdesign.model '{model}'")

    r_mean = float(tc["mean_diameter_mm"]) * MM / 2
    rpm_d = design.rpm
    u_d = design.u
    c0 = spouting_velocity(trace)
    c0_d = math.sqrt(2 * trace.cp * design.T_t0 * (
        1 - (trace.ambient_pressure / design.p_t0) ** ((trace.gamma - 1) / trace.gamma)))

    cu1_d = design.v1 * math.sin(design.alpha1)
    # Infeasible/failed designs have zero power -> K = 0 -> zero torque everywhere.
    K = (design.shaft_power / design.mdot) / (u_d * (cu1_d - u_d)) if design.shaft_power > 0 and cu1_d > u_d else 0.0

    cu1_t = cu1_d * c0 / c0_d                      # nozzle tangential velocity per sample
    stall_torque = trace.mass_flow * K * r_mean * cu1_t
    runaway_rpm = cu1_t * rpm_d / u_d                # u = c_u1  ->  zero torque

    return TurbineShaftModel(design=design, time=trace.time, stall_torque=stall_torque, runaway_rpm=runaway_rpm,
                             rotor_inertia=float(tc["rotor_inertia_kg_m2"]),
                             duration=float(cfg["run"]["duration_s"]))
