"""Tank blowdown -> supply line -> (turbine nozzles | atmosphere), solved with FullFlow.

Network
-------
    [Tank volume] --(supply line: CdA orifice | Fanno hose)--> [plenum] --(turbine C-D nozzles)--> ambient
        | wall heat h*A

With `nozzle=None` the supply line discharges straight to ambient. That is the
configuration of the tank blowdown test, used to validate the supply-line model.

The plenum pressure is an algebraic unknown closed by a mass balance. Throttling
an ideal gas is isenthalpic, so the plenum total temperature equals the tank temperature.
All outputs are on the global sample grid (run.sample_rate_hz, 10 Hz).
"""
from __future__ import annotations

import contextlib
import io
import math
from dataclasses import dataclass

import numpy as np

from sizer.config import GAL, MM, PSI
from sizer.fluids import supply_line as sl
from sizer.fluids.gas import property_class
from sizer.interfaces import FluidsTrace, time_grid


@dataclass
class TankSpec:
    volume: float            # m^3
    p0: float                # Pa abs
    T0: float                # K
    hA: float                # W/K, gas-wall heat transfer
    T_wall: float            # K


def tank_spec_from_cfg(cfg: dict) -> TankSpec:
    t = cfg["fluids"]["tanks"]
    n = int(t["count"])
    p_amb = float(cfg["ambient"]["pressure_pa"])
    T = float(cfg["ambient"]["temperature_k"])
    return TankSpec(volume=n * float(t["volume_each_gal"]) * GAL,
                    p0=float(t["initial_pressure_psig"]) * PSI + p_amb, T0=T,
                    hA=n * float(t["wall_hA_w_per_k_each"]), T_wall=T)


def nozzle_throat_area(fluids_cfg: dict) -> float:
    nz = fluids_cfg["nozzles"]
    return int(nz["count"]) * math.pi / 4 * (float(nz["throat_diameter_mm"]) * MM) ** 2


def simulate(tank: TankSpec, line_cfg: dict, p_amb: float, duration: float, sample_rate_hz: float,
             nozzle: tuple[float, float] | None, gas_name: str = "air", gas_model: str = "perfect",
             verbose: bool = False) -> FluidsTrace:
    """Core FullFlow transient. nozzle = (throat_area_m2, expansion_ratio) or None for open discharge."""
    from fullflow import Balance, CompressibleOrifice, IsentropicNozzle, Lookup, Network, State, Transient, Volume

    dt = 1.0 / sample_rate_hz
    net = Network("Blowdown")
    gas_cls = property_class({"gas_model": gas_model})
    gas = Lookup("Air", net, gas_cls, gas_name, pressure=tank.p0, temperature=tank.T0)

    vol_kw = dict(volume=tank.volume, pressure=gas.pressure, temperature=gas.temperature, density=gas.density,
                  internal_energy=gas.internal_energy, enthalpy=gas.enthalpy, energy_variable="T")
    if tank.hA > 0:
        vol_kw["heat_rate"] = tank.hA * (tank.T_wall - gas.temperature)
    vessel = Volume("Tank", net, **vol_kw)

    # Downstream of the supply line: either an algebraic plenum feeding the nozzles, or ambient.
    g0, R0 = 1.4, 287.05
    if nozzle is not None:
        A_t, eps = nozzle
        fp = math.sqrt(g0 / R0 * (2 / (g0 + 1)) ** ((g0 + 1) / (g0 - 1)))
        p_guess = 0.7 * tank.p0
        p_down = State(p_guess, bounds=(p_amb, None), keep_feasible=True)
        mdot_nozzle = State(A_t * p_guess * fp / math.sqrt(tank.T0))
    else:
        p_down = p_amb

    model = line_cfg["model"]
    info: dict = {"supply_line_model": model}
    if model == "cda":
        cda = sl.cda_area(line_cfg)
        info["supply_line_CdA_m2"] = cda
        CompressibleOrifice(
            "Supply line", net, upstream_total_pressure=vessel.pressure,
            upstream_total_temperature=vessel.temperature, downstream_pressure=p_down,
            discharge_coefficient=1.0, cross_sectional_area=cda, gas_constant=gas.gas_constant,
            specific_heat_ratio=gas.specific_heat_ratio, upstream_static_enthalpy=gas.enthalpy,
            upstream_static_temperature=vessel.temperature, mass_flow=vessel.mass_flow_out)
    elif model == "hose":
        geom = sl.hose_geometry(line_cfg)
        table = sl.FannoTable(gamma=g0)
        info["supply_line_CdA_m2"] = sl.equivalent_cda(geom, table, tank.p0, tank.T0, R0, g0)
        info["hose_minor_K_ref"] = geom.minor_k_ref
        sl.make_fanno_component()(
            "Supply line", net, upstream_total_pressure=vessel.pressure,
            upstream_total_temperature=vessel.temperature, downstream_pressure=p_down,
            mass_flow=vessel.mass_flow_out, gas_constant=gas.gas_constant, geometry=geom, table=table)
    else:
        raise ValueError(f"fluids.supply_line.model must be 'cda' or 'hose', got '{model}'")

    if nozzle is not None:
        IsentropicNozzle(
            "Turbine nozzles", net, upstream_total_pressure=p_down, upstream_total_temperature=vessel.temperature,
            ambient_pressure=p_amb, specific_heat_ratio=gas.specific_heat_ratio, gas_constant=gas.gas_constant,
            throat_area=A_t, expansion_ratio=eps, mass_flow=mdot_nozzle)
        Balance("Plenum mass balance", net, variable=p_down, function=vessel.mass_flow_out - mdot_nozzle)

    tracks = {"p_tank": vessel.pressure, "T_tank": vessel.temperature, "mdot": vessel.mass_flow_out,
              "gamma": gas.specific_heat_ratio, "R": gas.gas_constant}
    if nozzle is not None:
        tracks["p_in"] = p_down
    for name, st in tracks.items():
        net.track(name, st)

    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        result = Transient(net).solve(dt=dt, t_final=duration, verbose=verbose)

    tr = result["tracked"]
    t_raw = np.asarray(tr["p_tank"]["time"], dtype=float)
    raw = {k: np.asarray(tr[k]["values"], dtype=float) for k in tracks}
    # Row 0 of algebraic quantities is the initial guess, not a solution: take the first solved step.
    for k in ("mdot", "p_in", "gamma", "R"):
        if k in raw and len(t_raw) > 1:
            raw[k][0] = raw[k][1]

    t = time_grid(duration, sample_rate_hz)
    vals = {k: np.interp(t, t_raw, v) for k, v in raw.items()}
    gamma, R = float(np.mean(vals["gamma"])), float(np.mean(vals["R"]))
    p_in = vals.get("p_in", vals["p_tank"])
    return FluidsTrace(
        time=t, tank_pressure=vals["p_tank"], tank_temperature=vals["T_tank"],
        inlet_total_pressure=p_in, inlet_total_temperature=vals["T_tank"], mass_flow=vals["mdot"],
        ambient_pressure=p_amb, gamma=gamma, gas_constant=R, cp=gamma * R / (gamma - 1),
        nozzle_throat_area=nozzle[0] if nozzle else 0.0,
        meta={**info, "tank_volume_m3": tank.volume, "initial_pressure_pa": tank.p0,
              "air_used_kg": float(np.trapezoid(vals["mdot"], t))})


def run_blowdown(cfg: dict) -> FluidsTrace:
    """Turbine run: tank(s) -> supply line -> turbine nozzles, over run.duration_s."""
    f = cfg["fluids"]
    return simulate(
        tank=tank_spec_from_cfg(cfg), line_cfg=f["supply_line"], p_amb=float(cfg["ambient"]["pressure_pa"]),
        duration=float(cfg["run"]["duration_s"]), sample_rate_hz=float(cfg["run"]["sample_rate_hz"]),
        nozzle=(nozzle_throat_area(f), float(f["nozzles"]["expansion_ratio"])),
        gas_name=f["gas"], gas_model=f.get("gas_model", "perfect"), verbose=bool(f["solver"].get("verbose", False)))
