"""Tank blowdown -> supply line -> (turbine nozzles | atmosphere), solved with FullFlow.

Network
-------
    [Tank volume] --(optional regulator)--(supply line: CdA orifice | Fanno hose)--> [plenum] --(turbine C-D nozzles)--> ambient
        | wall heat: constant h*A | natural convection h(Ra)*area | power law C*dT^n (calibrated)

With `nozzle=None` the supply line discharges straight to ambient. That is the
configuration of the tank blowdown test, used to validate the supply-line model.
The regulator is a pressure-reducing valve with the two classic non-idealities (see RegulatorSpec):
    p_out = min(setpoint + inlet_sensitivity*(p_tank - reference_inlet) - droop*mdot,  p_tank - dropout_dp)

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
from sizer.fluids.gas import GASES, isentropic_enthalpy_drop, lookup_spec
from sizer.interfaces import FluidsTrace, time_grid


@dataclass
class TankSpec:
    volume: float            # m^3
    p0: float                # Pa abs
    T0: float                # K
    hA: float                # W/K, gas-wall heat transfer (heat_model = "constant")
    T_wall: float            # K
    heat_model: str = "constant"   # "constant" (hA) | "natural" (natural convection, real gas only) | "power"
    wall_area: float = 0.0   # m^2, inner wall area (heat_model = "natural")
    h_scale: float = 1.0     # multiplier on the natural-convection h
    power_c: float = 0.0     # W/K^n, total over all tanks (heat_model = "power"): q = C * dT^n
    power_n: float = 1.0


POWER_LAW_SMOOTHING_K = 0.1   # dT^n is smoothed below this so the Newton Jacobian stays finite at dT = 0


def power_law_heat(c: float, n: float, dT):
    """q = C * sign(dT) * |dT|^n, smoothed near dT = 0. Works on floats and numpy arrays."""
    return c * dT * (dT * dT + POWER_LAW_SMOOTHING_K**2) ** ((n - 1) / 2)


@dataclass
class RegulatorSpec:
    """Pressure-reducing regulator with supply-pressure effect and flow droop.

    p_out = min(setpoint + inlet_sensitivity*(p_in - reference_inlet) - droop*mdot,  p_in - dropout_dp)

    inlet_sensitivity  d(p_out)/d(p_in) [-]: > 0 means the outlet sags as the tank empties
                       (supply-pressure effect of a single-stage regulator).
    droop              outlet drop per unit flow [Pa per kg/s] (spring/diaphragm proportional droop).
    """
    setpoint: float                  # Pa abs, outlet at reference_inlet and zero flow
    reference_inlet: float           # Pa abs
    inlet_sensitivity: float = 0.0
    droop: float = 0.0               # Pa / (kg/s)
    dropout_dp: float = 0.0          # Pa

    def outlet(self, p_in, mdot=0.0):
        cmd = self.setpoint + self.inlet_sensitivity * (p_in - self.reference_inlet) - self.droop * mdot
        return min(cmd, p_in - self.dropout_dp)


def regulator_spec_from_cfg(reg: dict, p_amb: float) -> RegulatorSpec:
    return RegulatorSpec(setpoint=float(reg["setpoint_psig"]) * PSI + p_amb,
                         reference_inlet=float(reg["reference_inlet_psig"]) * PSI + p_amb,
                         inlet_sensitivity=float(reg.get("inlet_sensitivity") or 0.0),
                         droop=float(reg.get("droop_psi_per_g_s") or 0.0) * PSI * 1e3,
                         dropout_dp=float(reg.get("dropout_dp_psi") or 0.0) * PSI)


def tank_spec_from_cfg(cfg: dict) -> TankSpec:
    t = cfg["fluids"]["tanks"]
    n = int(t["count"])
    p_amb = float(cfg["ambient"]["pressure_pa"])
    T = float(cfg["ambient"]["temperature_k"])
    w = t.get("wall_heat") or {"model": "constant"}
    return TankSpec(volume=n * float(t["volume_each_gal"]) * GAL,
                    p0=float(t["initial_pressure_psig"]) * PSI + p_amb, T0=T,
                    hA=n * float(t.get("wall_hA_w_per_k_each") or 0.0), T_wall=T, heat_model=w["model"],
                    wall_area=n * float(w.get("wall_area_m2_each") or 0.0), h_scale=float(w.get("natural_h_scale", 1.0)),
                    power_c=n * float(w.get("power_c_each") or 0.0), power_n=float(w.get("power_n", 1.0)))


def nozzle_throat_area(fluids_cfg: dict) -> float:
    """Total turbine nozzle throat area [m^2]. Only the total matters to the blowdown;
    the nozzle count is a turbine-side choice (per-nozzle diameter follows from both)."""
    return float(fluids_cfg["nozzles"]["total_throat_area_mm2"]) * MM**2


def nozzle_throat_diameter(cfg: dict) -> float:
    """Per-nozzle throat diameter [m]."""
    count = int(cfg["turbine"]["nozzle_count"])
    return math.sqrt(4 * nozzle_throat_area(cfg["fluids"]) / (math.pi * count))


def make_power_law_heat_component():
    from fullflow import Component

    class PowerLawWallHeat(Component):
        """Wall-to-gas heat q = C * (T_wall - T)^n (smoothed at dT = 0). n ~ 0.5 = transient wall conduction."""

        def __init__(self, name, network, wall_temperature, fluid_temperature, coefficient, exponent, heat_rate=None):
            self.setup()

        def evaluate_states(self):
            dT = self.wall_temperature.value - self.fluid_temperature.value
            self.heat_rate.value = power_law_heat(self.coefficient.value, self.exponent.value, dT)

    return PowerLawWallHeat


def make_regulator_component():
    from fullflow import Component

    class PressureRegulator(Component):
        """Regulator outlet command from inlet pressure and flow (see RegulatorSpec)."""

        def __init__(self, name, network, inlet_pressure, mass_flow, setpoint, reference_inlet, inlet_sensitivity,
                     droop, dropout_dp, outlet_pressure=None):
            self.setup()

        def evaluate_states(self):
            spec = RegulatorSpec(self.setpoint.value, self.reference_inlet.value, self.inlet_sensitivity.value,
                                 self.droop.value, self.dropout_dp.value)
            self.outlet_pressure.value = spec.outlet(self.inlet_pressure.value, self.mass_flow.value)

    return PressureRegulator


def simulate(tank: TankSpec, line_cfg: dict, p_amb: float, duration: float, sample_rate_hz: float,
             nozzle: tuple[float, float] | None, gas_name: str = "air", gas_model: str = "real",
             verbose: bool = False, regulator: RegulatorSpec | None = None,
             progress: bool = False) -> FluidsTrace:
    """Core FullFlow transient. nozzle = (throat_area_m2, expansion_ratio) or None for open discharge.
    regulator = RegulatorSpec or None for no regulator. With flow droop the regulator outlet pressure
    is an algebraic unknown closed by a Balance (outlet = command(p_tank, mdot)).

    Tank state uses the selected gas model (real gas by default). The orifice / nozzle flow
    equations are FullFlow's ideal-gas forms with R = 287.05, gamma = 1.4 (< ~1% effect on mdot).
    """
    from fullflow import (Balance, CompressibleOrifice, IsentropicNozzle, Lookup, NaturalConvection, Network,
                          State, Transient, Volume)

    dt = 1.0 / sample_rate_hz
    net = Network("Blowdown")
    gas_cls, lookup_name = lookup_spec(gas_model, gas_name)
    gas = Lookup("Air", net, gas_cls, lookup_name, pressure=tank.p0, temperature=tank.T0)
    R_flow, g_flow = GASES[gas_name]

    vol_kw = dict(volume=tank.volume, pressure=gas.pressure, temperature=gas.temperature, density=gas.density,
                  internal_energy=gas.internal_energy, enthalpy=gas.enthalpy, energy_variable="T")
    conv = None
    if tank.heat_model == "natural":
        if gas_model != "real":
            raise ValueError("natural-convection wall heat needs gas_model: real (transport properties)")
        # High-Ra correlation Nu = 0.13 Ra^(1/3): h is independent of the length scale.
        conv = NaturalConvection(
            "Tank wall convection", net, wall_temperature=tank.T_wall, fluid_temperature=gas.temperature,
            characteristic_length=tank.volume ** (1 / 3), fluid_density=gas.density,
            fluid_specific_heat=gas.specific_heat_cp, fluid_dynamic_viscosity=gas.dynamic_viscosity,
            fluid_conductivity=gas.thermal_conductivity, thermal_expansion_coefficient=gas.thermal_expansion_coefficient)
        vol_kw["heat_rate"] = tank.h_scale * tank.wall_area * conv.convection_coefficient * (tank.T_wall - gas.temperature)
    elif tank.heat_model == "power":
        wall = make_power_law_heat_component()("Tank wall heat", net, wall_temperature=tank.T_wall,
                                               fluid_temperature=gas.temperature, coefficient=tank.power_c,
                                               exponent=tank.power_n)
        vol_kw["heat_rate"] = wall.heat_rate
    elif tank.heat_model == "constant":
        if tank.hA > 0:
            vol_kw["heat_rate"] = tank.hA * (tank.T_wall - gas.temperature)
    else:
        raise ValueError(f"tank heat_model must be 'constant', 'natural' or 'power', got '{tank.heat_model}'")
    vessel = Volume("Tank", net, **vol_kw)

    p_line_in = vessel.pressure
    reg = None
    if regulator is not None:
        r = regulator
        reg = make_regulator_component()(
            "Regulator", net, inlet_pressure=vessel.pressure,
            mass_flow=vessel.mass_flow_out if r.droop > 0 else 0.0, setpoint=r.setpoint,
            reference_inlet=r.reference_inlet, inlet_sensitivity=r.inlet_sensitivity, droop=r.droop,
            dropout_dp=r.dropout_dp)
        if r.droop > 0:
            # Outlet depends on the flow it drives: iterate the outlet pressure to the command.
            p_line_in = State(r.outlet(tank.p0), bounds=(p_amb, None), keep_feasible=True)
        else:
            p_line_in = reg.outlet_pressure

    # Downstream of the supply line: either an algebraic plenum feeding the nozzles, or ambient.
    g0, R0 = g_flow, R_flow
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
            "Supply line", net, upstream_total_pressure=p_line_in,
            upstream_total_temperature=vessel.temperature, downstream_pressure=p_down,
            discharge_coefficient=1.0, cross_sectional_area=cda, gas_constant=R_flow,
            specific_heat_ratio=g_flow, upstream_static_enthalpy=gas.enthalpy,
            upstream_static_temperature=vessel.temperature, mass_flow=vessel.mass_flow_out)
    elif model == "hose":
        geom = sl.hose_geometry(line_cfg)
        table = sl.FannoTable(gamma=g0)
        info["supply_line_CdA_m2"] = sl.equivalent_cda(geom, table, tank.p0, tank.T0, R0, g0)
        info["hose_minor_K_ref"] = geom.minor_k_ref
        sl.make_fanno_component()(
            "Supply line", net, upstream_total_pressure=p_line_in,
            upstream_total_temperature=vessel.temperature, downstream_pressure=p_down,
            mass_flow=vessel.mass_flow_out, gas_constant=R_flow, geometry=geom, table=table)
    else:
        raise ValueError(f"fluids.supply_line.model must be 'cda' or 'hose', got '{model}'")

    if reg is not None and regulator.droop > 0:
        Balance("Regulator outlet", net, variable=p_line_in, function=p_line_in - reg.outlet_pressure)

    if nozzle is not None:
        IsentropicNozzle(
            "Turbine nozzles", net, upstream_total_pressure=p_down, upstream_total_temperature=vessel.temperature,
            ambient_pressure=p_amb, specific_heat_ratio=g_flow, gas_constant=R_flow,
            throat_area=A_t, expansion_ratio=eps, mass_flow=mdot_nozzle)
        Balance("Plenum mass balance", net, variable=p_down, function=vessel.mass_flow_out - mdot_nozzle)

    tracks = {"p_tank": vessel.pressure, "T_tank": vessel.temperature, "mdot": vessel.mass_flow_out}
    if nozzle is not None:
        tracks["p_in"] = p_down
    if regulator is not None:
        tracks["p_reg"] = p_line_in
    if conv is not None:
        tracks["h_wall"] = conv.convection_coefficient
    if tank.heat_model == "power":
        tracks["q_wall"] = vol_kw["heat_rate"]
    for name, st in tracks.items():
        net.track(name, st)

    # Solve in 1 s chunks (Transient.solve continues from the current time and returns only the
    # new segment) so a progress bar can follow the run. Results are identical to one solve.
    from tqdm.auto import tqdm
    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    solver = Transient(net)
    stops = list(np.arange(1.0, duration, 1.0)) + [duration]
    segments = []
    bar = tqdm(total=duration, desc="blowdown", unit="s", disable=not progress, leave=False,
               bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f} s sim [{elapsed}<{remaining}]")
    with sink:
        for t_stop in stops:
            segments.append(solver.solve(dt=dt, t_final=float(t_stop), verbose=verbose)["tracked"])
            bar.update(float(t_stop) - bar.n)
    bar.close()

    def joined(name, field):
        # consecutive segments share their boundary sample; drop the duplicate
        parts = [np.asarray(seg[name][field], dtype=float) for seg in segments]
        return np.concatenate([parts[0]] + [q[1:] for q in parts[1:]])
    t_raw = joined("p_tank", "time")
    raw = {k: joined(k, "values") for k in tracks}
    # Row 0 of algebraic quantities is the initial guess, not a solution: take the first solved step.
    for k in ("mdot", "p_in", "p_reg", "h_wall", "q_wall"):
        if k in raw and len(t_raw) > 1:
            raw[k][0] = raw[k][1]

    t = time_grid(duration, sample_rate_hz)
    vals = {k: np.interp(t, t_raw, v) for k, v in raw.items()}
    p_in = vals.get("p_in", vals.get("p_reg", vals["p_tank"]))
    extra = {}
    if "p_reg" in vals:
        extra["regulator_outlet_pressure"] = vals["p_reg"]
    if "h_wall" in vals:
        extra["wall_h_w_m2k"] = vals["h_wall"]
        extra["wall_heat_rate_w"] = tank.h_scale * tank.wall_area * vals["h_wall"] * (tank.T_wall - vals["T_tank"])
    if "q_wall" in vals:
        extra["wall_heat_rate_w"] = vals["q_wall"]
    return FluidsTrace(
        time=t, tank_pressure=vals["p_tank"], tank_temperature=vals["T_tank"],
        inlet_total_pressure=p_in, inlet_total_temperature=vals["T_tank"], mass_flow=vals["mdot"],
        isentropic_enthalpy_drop=isentropic_enthalpy_drop(p_in, vals["T_tank"], p_amb, gas_model, gas_name),
        ambient_pressure=p_amb, gamma=g_flow, gas_constant=R_flow, cp=g_flow * R_flow / (g_flow - 1),
        nozzle_throat_area=nozzle[0] if nozzle else 0.0, gas_model=gas_model,
        meta={**info, "tank_volume_m3": tank.volume, "initial_pressure_pa": tank.p0,
              "air_used_kg": float(np.trapezoid(vals["mdot"], t)), **extra})


def run_blowdown(cfg: dict, progress: bool = False) -> FluidsTrace:
    """Turbine run: tank(s) -> [regulator] -> supply line -> turbine nozzles, over run.duration_s."""
    f = cfg["fluids"]
    reg_cfg = f.get("regulator") or {}
    regulator = (regulator_spec_from_cfg(reg_cfg, float(cfg["ambient"]["pressure_pa"]))
                 if reg_cfg.get("enabled") else None)
    return simulate(
        tank=tank_spec_from_cfg(cfg), line_cfg=f["supply_line"], p_amb=float(cfg["ambient"]["pressure_pa"]),
        duration=float(cfg["run"]["duration_s"]), sample_rate_hz=float(cfg["run"]["sample_rate_hz"]),
        nozzle=(nozzle_throat_area(f), float(f["nozzles"]["expansion_ratio"])),
        gas_name=f["gas"], gas_model=f.get("gas_model", "real"), verbose=bool(f["solver"].get("verbose", False)),
        regulator=regulator, progress=progress)
