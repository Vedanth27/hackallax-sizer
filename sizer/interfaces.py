"""Data contracts passed between the pipeline stages.

    config.yaml
        |
        v
    fluids.run_blowdown(cfg)            -> FluidsTrace
        |
        v
    turbine.design_turbine(cfg, trace)  -> TurbineDesign
    turbine.build_shaft_model(...)      -> TurbineShaftModel
        |
        v
    drivetrain.evaluate(shaft, cfg)     -> DrivetrainResult     (gearbox + generator + load)

Each stage only depends on the dataclass handed to it plus its own config
section, so stages can be developed and tested independently. All values SI.

RULE: every time series passed between stages is sampled on the same uniform
grid, time_grid(duration, run.sample_rate_hz) -> 10 Hz, t = 0, 0.1, ..., 30.0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def time_grid(duration: float, sample_rate_hz: float) -> np.ndarray:
    """The single shared sample grid: 0 .. duration inclusive at sample_rate_hz."""
    n = int(round(duration * sample_rate_hz))
    return np.arange(n + 1) / sample_rate_hz


def check_grid(time: np.ndarray, sample_rate_hz: float, what: str) -> None:
    dt = np.diff(time)
    if time[0] != 0.0 or not np.allclose(dt, 1.0 / sample_rate_hz, rtol=1e-9, atol=1e-12):
        raise ValueError(f"{what}: time series must start at 0 and be sampled at {sample_rate_hz} Hz")


@dataclass
class FluidsTrace:
    """Time history of the air delivered to the turbine nozzle inlet."""
    time: np.ndarray                 # s
    tank_pressure: np.ndarray        # Pa (absolute)
    tank_temperature: np.ndarray     # K
    inlet_total_pressure: np.ndarray # Pa, turbine nozzle inlet (after supply line)
    inlet_total_temperature: np.ndarray  # K
    mass_flow: np.ndarray            # kg/s through the turbine
    isentropic_enthalpy_drop: np.ndarray  # J/kg, inlet total state -> ambient static (real gas by default)
    ambient_pressure: float          # Pa
    gamma: float                     # ideal-gas reference values (flow equations); use
    gas_constant: float              # J/kg/K   isentropic_enthalpy_drop for energy
    cp: float                        # J/kg/K
    nozzle_throat_area: float        # m^2, total
    gas_model: str = "real"
    meta: dict = field(default_factory=dict)

    def at(self, t: float) -> dict:
        """Linearly interpolated state at time t."""
        def interp(arr):
            return float(np.interp(t, self.time, arr))
        return dict(p_t0=interp(self.inlet_total_pressure), T_t0=interp(self.inlet_total_temperature),
                    mdot=interp(self.mass_flow), p_tank=interp(self.tank_pressure),
                    T_tank=interp(self.tank_temperature), dh_is=interp(self.isentropic_enthalpy_drop))

    def isentropic_power(self) -> np.ndarray:
        """Ideal power available expanding inlet total state to ambient [W]."""
        return self.mass_flow * self.isentropic_enthalpy_drop


@dataclass
class TurbineDesign:
    """Design-point result of the turbine sizing."""
    feasible: bool
    message: str
    rpm: float
    shaft_power: float               # W at design point
    mdot: float                      # kg/s at design point
    p_t0: float                      # Pa
    T_t0: float                      # K
    eta_ts: float                    # total-to-static efficiency
    eta_tt: float
    u: float                         # mean blade speed m/s
    velocity_ratio: float            # u / c0 (c0 = isentropic spouting velocity)
    v1: float                        # stator exit absolute velocity m/s
    alpha1: float                    # stator exit angle from axial, rad
    geometry: dict = field(default_factory=dict)   # D_mean, D_tip, l_rotor, ... (m)
    losses: dict = field(default_factory=dict)     # loss breakdown (zeta_*)
    raw: object = None               # RocketTurbines Turbine1D object (for printing/plotting)


@dataclass
class TurbineShaftModel:
    """What the turbine hands to the drivetrain: a torque-speed line per time sample.

    The drivetrain decides the shaft speed (it sets the load). At each sample k
    the turbine torque is linear in speed:

        torque_k(rpm) = stall_torque[k] * (1 - rpm / runaway_rpm[k])

    torque()/power() interpolate between samples for ODE solvers that need it.
    """
    design: TurbineDesign
    time: np.ndarray                 # s, shared 10 Hz grid
    stall_torque: np.ndarray         # N*m at 0 rpm
    runaway_rpm: np.ndarray          # rpm at which torque reaches 0
    rotor_inertia: float             # kg*m^2, turbine rotor only
    duration: float                  # s, scored run length

    def torque(self, t: float, rpm: float) -> float:
        stall = np.interp(t, self.time, self.stall_torque)
        runaway = np.interp(t, self.time, self.runaway_rpm)
        return float(stall * (1.0 - rpm / runaway)) if runaway > 0 else 0.0

    def power(self, t: float, rpm: float) -> float:
        return self.torque(t, rpm) * rpm * np.pi / 30.0


@dataclass
class DrivetrainResult:
    """Returned by every drivetrain model. electrical_* is the score."""
    time: np.ndarray                 # s
    turbine_rpm: np.ndarray
    shaft_power: np.ndarray          # W at turbine shaft
    electrical_power: np.ndarray     # W into load resistor (V^2/R)
    energy_j: float                  # integral of electrical_power over the run
    average_power_w: float           # 30 s average (scored)
    peak_1s_power_w: float           # best 1 s window average (scored)
    extra: dict = field(default_factory=dict)  # any model-specific traces (current, voltage, ...)


def rolling_peak(time: np.ndarray, power: np.ndarray, window: float = 1.0) -> float:
    """Best average power over any `window`-second window."""
    if time[-1] - time[0] <= window:
        return float(np.trapezoid(power, time) / max(time[-1] - time[0], 1e-12))
    energy = np.concatenate([[0.0], np.cumsum(0.5 * (power[1:] + power[:-1]) * np.diff(time))])
    t_end = time + window
    mask = t_end <= time[-1]
    e_end = np.interp(t_end[mask], time, energy)
    return float(np.max((e_end - energy[mask]) / window))
