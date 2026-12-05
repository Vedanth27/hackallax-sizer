"""Tank blowdown -> supply line -> turbine nozzles, solved with FullFlow.

Network
-------
    [Tank volume]  --(CompressibleOrifice: hose + QD)-->  [nozzle inlet plenum]
        |  wall heat (h*A)                                     |
                                                  (IsentropicNozzle: turbine stator, choked)
                                                               v
                                                           ambient

The plenum pressure is an algebraic unknown closed by a mass balance
(supply-line flow == nozzle flow). Throttling an ideal gas is isenthalpic, so
the nozzle inlet total temperature equals the tank temperature.
"""
from __future__ import annotations

import contextlib
import io
import math

import numpy as np

from sizer.config import GAL, MM, PSI
from sizer.interfaces import FluidsTrace


def supply_line_area(fluids_cfg: dict) -> float:
    """Effective flow area Cd*A [m^2] of the hose + quick-disconnect."""
    line = fluids_cfg["supply_line"]
    if line.get("cv"):
        # ISO 6358 rule of thumb: effective area S [mm^2] ~= 18 * Cv (already includes Cd)
        return 18.0 * float(line["cv"]) * MM**2
    d = float(line["effective_diameter_mm"]) * MM
    return float(line["discharge_coefficient"]) * math.pi / 4 * d**2


def nozzle_throat_area(fluids_cfg: dict) -> float:
    nz = fluids_cfg["nozzles"]
    return int(nz["count"]) * math.pi / 4 * (float(nz["throat_diameter_mm"]) * MM) ** 2


def run_blowdown(cfg: dict) -> FluidsTrace:
    """Run the transient blowdown for cfg['run']['duration_s']."""
    from fullflow import Balance, CompressibleOrifice, IsentropicNozzle, Lookup, Network, State, Transient, Volume
    from thermoprop import IdealGas as TPIdealGas

    f = cfg["fluids"]
    p_amb = float(cfg["ambient"]["pressure_pa"])
    T_amb = float(cfg["ambient"]["temperature_k"])
    duration = float(cfg["run"]["duration_s"])

    n_tanks = int(f["tanks"]["count"])
    V = n_tanks * float(f["tanks"]["volume_each_gal"]) * GAL
    p0 = float(f["tanks"]["initial_pressure_psig"]) * PSI + p_amb
    hA = n_tanks * float(f["tanks"]["wall_hA_w_per_k_each"])
    CdA_line = supply_line_area(f)
    A_t = nozzle_throat_area(f)

    net = Network("Blowdown")
    gas = Lookup("Air", net, TPIdealGas, f["gas"], pressure=p0, temperature=T_amb)

    # Initial guesses for the algebraic unknowns: both restrictions choked in series.
    g0, R0 = 1.4, 287.05
    fp = math.sqrt(g0 / R0 * (2 / (g0 + 1)) ** ((g0 + 1) / (g0 - 1)))
    p_in_guess = min(p0 * CdA_line / A_t, 0.95 * p0)
    p_in = State(max(p_in_guess, 1.05 * p_amb), bounds=(p_amb, None), keep_feasible=True)
    mdot_nozzle = State(A_t * p_in.value * fp / math.sqrt(T_amb))

    volume_kwargs = dict(volume=V, pressure=gas.pressure, temperature=gas.temperature, density=gas.density,
                         internal_energy=gas.internal_energy, enthalpy=gas.enthalpy, energy_variable="T")
    if hA > 0:
        volume_kwargs["heat_rate"] = hA * (T_amb - gas.temperature)
    tank = Volume("Tank", net, **volume_kwargs)

    line = CompressibleOrifice(
        "Supply line", net,
        upstream_total_pressure=tank.pressure, upstream_total_temperature=tank.temperature,
        downstream_pressure=p_in, discharge_coefficient=1.0, cross_sectional_area=CdA_line,
        gas_constant=gas.gas_constant, specific_heat_ratio=gas.specific_heat_ratio,
        upstream_static_enthalpy=gas.enthalpy, upstream_static_temperature=tank.temperature,
        mass_flow=tank.mass_flow_out)

    IsentropicNozzle(
        "Turbine nozzles", net,
        upstream_total_pressure=p_in, upstream_total_temperature=tank.temperature,
        ambient_pressure=p_amb, specific_heat_ratio=gas.specific_heat_ratio, gas_constant=gas.gas_constant,
        throat_area=A_t, expansion_ratio=float(f["nozzles"]["expansion_ratio"]), mass_flow=mdot_nozzle)

    Balance("Plenum mass balance", net, variable=p_in, function=tank.mass_flow_out - mdot_nozzle)

    tracks = {"p_tank": tank.pressure, "T_tank": tank.temperature, "p_in": p_in, "mdot": mdot_nozzle,
              "choked": line.choked, "gamma": gas.specific_heat_ratio, "R": gas.gas_constant}
    for name, st in tracks.items():
        net.track(name, st)

    verbose = bool(f["solver"].get("verbose", False))
    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        result = Transient(net).solve(dt=float(f["solver"]["dt_s"]), t_final=duration, verbose=verbose)

    tr = result["tracked"]
    t = np.asarray(tr["p_tank"]["time"], dtype=float)
    vals = {k: np.asarray(tr[k]["values"]) for k in tracks}
    # Row 0 of the algebraic unknowns holds the initial guess, not a solution: use the first solved step.
    for k in ("p_in", "mdot", "choked", "gamma", "R"):
        if len(t) > 1:
            vals[k][0] = vals[k][1]

    gamma = float(np.mean(vals["gamma"]))
    R = float(np.mean(vals["R"]))
    return FluidsTrace(
        time=t,
        tank_pressure=vals["p_tank"].astype(float),
        tank_temperature=vals["T_tank"].astype(float),
        inlet_total_pressure=vals["p_in"].astype(float),
        inlet_total_temperature=vals["T_tank"].astype(float),
        mass_flow=vals["mdot"].astype(float),
        supply_line_choked=vals["choked"].astype(bool),
        ambient_pressure=p_amb,
        gamma=gamma,
        gas_constant=R,
        cp=gamma * R / (gamma - 1),
        nozzle_throat_area=A_t,
        meta={"tank_volume_m3": V, "supply_line_CdA_m2": CdA_line, "initial_pressure_pa": p0,
              "air_used_kg": float(np.trapezoid(vals["mdot"].astype(float), t))},
    )
