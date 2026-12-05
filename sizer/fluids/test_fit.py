"""Fit the combined supply-line CdA (and tank wall h*A) to tank-blowdown test data.

Test setup: tank(s) charged, then vented through the supply line to atmosphere.
Measured: tank pressure vs time, initial temperature, rough final temperature.

Fit model (fast, used inside least squares):
    dm/dt     = -mdot(CdA, p, T, p_amb)          ideal-gas orifice, choked/subsonic
    m cv dT/dt = -mdot R T + hA (T_wall - T)      lumped tank energy balance
    p = m R T / V
Free parameters: CdA, hA (optional), and a small start-time offset.

The fitted CdA is then re-run through the FullFlow network (both the `cda` and
`hose` supply-line models) so the production model is checked against the data.
"""
from __future__ import annotations

import copy
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

from sizer.config import GAL, MM, PSI
from sizer.fluids import supply_line as sl
from sizer.fluids.blowdown import TankSpec, simulate
from sizer.interfaces import time_grid

R_AIR, G_AIR = 287.05, 1.4
CV_AIR = R_AIR / (G_AIR - 1)

PRESSURE_UNITS = {  # (scale to Pa, is_gauge)
    "psig": (PSI, True), "psia": (PSI, False), "bar_g": (1e5, True), "bar_a": (1e5, False),
    "kpa_g": (1e3, True), "kpa_a": (1e3, False), "pa_g": (1.0, True), "pa_a": (1.0, False),
}
TIME_UNITS = {"s": 1.0, "ms": 1e-3}


@dataclass
class BlowdownData:
    time: np.ndarray        # s, 10 Hz grid starting at valve opening
    pressure: np.ndarray    # Pa abs
    raw_time: np.ndarray
    raw_pressure: np.ndarray
    t_open_raw: float       # s, valve-opening time in the raw file
    p_initial: float        # Pa abs, plateau pressure before opening
    noise: float            # Pa, std of the plateau (sensor noise)


@dataclass
class FitResult:
    cda_m2: float
    cda_sigma_m2: float
    hA: float
    hA_sigma: float
    t_offset: float
    rms_error_pa: float
    data: BlowdownData
    tank: TankSpec
    model_time: np.ndarray
    model_pressure: np.ndarray
    model_temperature: np.ndarray
    extras: dict = field(default_factory=dict)

    @property
    def cda_mm2(self) -> float:
        return self.cda_m2 / MM**2

    @property
    def equivalent_diameter_mm(self) -> float:
        return math.sqrt(4 * self.cda_m2 / math.pi) / MM


def load_blowdown_csv(tcfg: dict, p_amb: float, sample_rate_hz: float) -> BlowdownData:
    path = Path(tcfg["csv"])
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} is empty")
    cols = {c.strip(): c for c in rows[0]}
    tcol, pcol = tcfg["time_column"], tcfg["pressure_column"]
    for c in (tcol, pcol):
        if c not in cols:
            raise KeyError(f"Column '{c}' not in {path}. Available: {list(cols)}")
    t_raw, p_raw = [], []
    for r in rows:
        try:
            t_raw.append(float(r[cols[tcol]]))
            p_raw.append(float(r[cols[pcol]]))
        except (TypeError, ValueError):
            continue  # skip blank / non-numeric rows
    t_raw = np.asarray(t_raw) * TIME_UNITS[tcfg["time_units"]]
    scale, gauge = PRESSURE_UNITS[tcfg["pressure_units"]]
    p_raw = np.asarray(p_raw) * scale + (p_amb if gauge else 0.0)
    order = np.argsort(t_raw)
    t_raw, p_raw = t_raw[order], p_raw[order]

    win = tcfg.get("fit_window") or {}
    # Initial plateau: assume the file starts before the valve opens.
    head = p_raw[: max(5, len(p_raw) // 50)]
    p_init, noise = float(np.median(head)), float(np.std(head))
    if win.get("start_s") is not None:
        t_open = float(win["start_s"])
        p_init = float(np.interp(t_open, t_raw, p_raw))
    else:
        # Robust drop detection, then extrapolate back along the initial slope to the opening time.
        threshold = max(0.02 * (p_init - p_amb), 5 * noise)
        crossing = np.nonzero(p_raw < p_init - threshold)[0]
        if not len(crossing):
            raise ValueError("No pressure drop found in the test data")
        t_cross = t_raw[crossing[0]]
        sel = (t_raw >= t_cross) & (t_raw <= t_cross + 1.0)
        slope = np.polyfit(t_raw[sel], p_raw[sel], 1)[0] if sel.sum() >= 3 else -threshold
        t_open = t_cross - threshold / max(-slope, 1e-9)
    t_end = float(win["end_s"]) if win.get("end_s") is not None else t_raw[-1]
    p_min = float(win.get("min_pressure_psig") or 0.0) * PSI + p_amb
    below = np.nonzero((t_raw > t_open) & (p_raw < p_min))[0]
    if len(below):
        t_end = min(t_end, t_raw[below[0]])

    # Resample to the global 10 Hz grid (rule: all series at run.sample_rate_hz).
    t = time_grid(t_end - t_open, sample_rate_hz)
    p = np.interp(t + t_open, t_raw, p_raw)
    return BlowdownData(time=t, pressure=p, raw_time=t_raw - t_open, raw_pressure=p_raw, t_open_raw=t_open,
                        p_initial=p_init, noise=noise)


def simulate_fast(cda: float, hA: float, tank: TankSpec, p_amb: float, t_eval: np.ndarray):
    m0 = tank.p0 * tank.volume / (R_AIR * tank.T0)

    def rhs(_, y):
        m, T = y
        p = m * R_AIR * T / tank.volume
        mdot = float(sl.orifice_mass_flow(cda, p, T, p_amb, G_AIR, R_AIR))
        return [-mdot, (-mdot * R_AIR * T + hA * (tank.T_wall - T)) / (m * CV_AIR)]

    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), [m0, tank.T0], t_eval=t_eval, method="LSODA",
                    rtol=1e-8, atol=[1e-9, 1e-6])
    m, T = sol.y
    return m * R_AIR * T / tank.volume, T


def fit_cda(cfg: dict) -> FitResult:
    tcfg = cfg["test_data"]["blowdown"]
    p_amb = float(cfg["ambient"]["pressure_pa"])
    rate = float(cfg["run"]["sample_rate_hz"])
    data = load_blowdown_csv(tcfg, p_amb, rate)

    T0 = float(tcfg["initial_temperature_k"])
    tank = TankSpec(volume=int(tcfg["tank_count"]) * float(tcfg["tank_volume_each_gal"]) * GAL,
                    p0=data.p_initial, T0=T0, hA=0.0, T_wall=T0)
    fit_hA = bool(tcfg.get("fit_heat_transfer", True))
    hA_fixed = int(tcfg["tank_count"]) * float(cfg["fluids"]["tanks"]["wall_hA_w_per_k_each"])

    # Initial CdA guess from the initial slope (isothermal choked estimate).
    n0 = max(2, int(0.5 * rate))
    dpdt = (data.pressure[n0] - data.pressure[0]) / data.time[n0]
    mdot0 = -dpdt * tank.volume / (R_AIR * T0)
    cda0 = max(mdot0 / float(sl.choked_mass_flow(1.0, tank.p0, T0)), 1e-7)

    p_scale = tank.p0 - p_amb

    def unpack(x):
        cda = x[0] * MM**2
        hA = x[1] if fit_hA else hA_fixed
        return cda, hA, x[-1]

    def model_at(cda, hA, dt0):
        """Model sampled at the data times. dt0 = time since true valve opening at the data's t=0."""
        t_model = np.maximum(data.time + dt0, 0.0)   # before opening -> initial state
        grid = np.unique(np.concatenate([[0.0], t_model]))
        p, T = simulate_fast(cda, hA, tank, p_amb, grid)
        return np.interp(t_model, grid, p), np.interp(t_model, grid, T)

    def residual(x):
        return (model_at(*unpack(x))[0] - data.pressure) / p_scale

    x0 = [cda0 / MM**2] + ([10.0] if fit_hA else []) + [0.0]
    lo = [1e-2] + ([0.0] if fit_hA else []) + [-1.0]
    hi = [500.0] + ([5000.0] if fit_hA else []) + [1.0]
    sol = least_squares(residual, x0, bounds=(lo, hi), x_scale="jac")

    cda, hA, dt0 = unpack(sol.x)
    dof = max(len(sol.fun) - len(sol.x), 1)
    s2 = float(sol.fun @ sol.fun) / dof
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        sig = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sig = np.full(len(sol.x), np.nan)
    p_model, T_model = model_at(cda, hA, dt0)
    return FitResult(
        cda_m2=cda, cda_sigma_m2=sig[0] * MM**2, hA=hA, hA_sigma=sig[1] if fit_hA else 0.0, t_offset=dt0,
        rms_error_pa=float(np.sqrt(np.mean((sol.fun * p_scale) ** 2))), data=data,
        tank=TankSpec(tank.volume, tank.p0, T0, hA, T0), model_time=data.time, model_pressure=p_model,
        model_temperature=T_model,
        extras={"final_temperature_estimate_k": tcfg.get("final_temperature_k_estimate")})


def validate_with_fullflow(cfg: dict, fit: FitResult) -> dict:
    """Re-run the test through FullFlow with both supply-line models."""
    p_amb = float(cfg["ambient"]["pressure_pa"])
    rate = float(cfg["run"]["sample_rate_hz"])
    duration = float(fit.data.time[-1])
    out = {}

    line_cda = copy.deepcopy(cfg["fluids"]["supply_line"])
    line_cda["model"] = "cda"
    line_cda["cda"] = {"cda_mm2": fit.cda_mm2}
    out["fullflow_cda"] = simulate(fit.tank, line_cda, p_amb, duration, rate, nozzle=None)

    line_hose = copy.deepcopy(cfg["fluids"]["supply_line"])
    line_hose["model"] = "hose"
    out["fullflow_hose"] = simulate(fit.tank, line_hose, p_amb, duration, rate, nozzle=None)

    # How much extra minor loss would the hose model need to match the test CdA?
    geom = sl.hose_geometry(line_hose)
    table = sl.FannoTable(gamma=G_AIR)
    out["hose_equivalent_cda_m2"] = sl.equivalent_cda(geom, table, fit.tank.p0, fit.tank.T0, R_AIR, G_AIR)

    def mismatch(extra_k):
        geom.minor_k_ref = base_k + extra_k
        return sl.equivalent_cda(geom, table, fit.tank.p0, fit.tank.T0, R_AIR, G_AIR) - fit.cda_m2

    base_k = geom.minor_k_ref
    try:
        out["hose_extra_K_to_match"] = brentq(mismatch, -base_k, 2000.0)
        out["hose_note"] = "add this K to fittings to make the hose model match the test"
    except ValueError:
        out["hose_extra_K_to_match"] = float("nan")
        out["hose_note"] = ("hose friction alone is MORE restrictive than the test even with zero fitting loss: "
                            "check hose lengths / ID / roughness" if out["hose_equivalent_cda_m2"] < fit.cda_m2
                            else "hose model cannot reach the test CdA within K <= 2000")
    geom.minor_k_ref = base_k
    return out
