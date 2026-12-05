"""Fit the hose CdA (and regulator behaviour) from a regulated tank blowdown.

Test rig:  tank -> regulator -> hose -> atmosphere.
Measured:  tank pressure, tank gas temperature, regulator outlet pressure vs time.

Stage 1 -- direct, no heat model.
    With p and T measured, the tank mass is known: m = rho_real(p, T) * V.
    The model mass m0 - integral(mdot) is fitted to it, with
        mdot     = CdA * p_out * F(T)                       FullFlow's orifice equation (choked here)
        p_out    = regulator command (RegulatorSpec)       setpoint, inlet sensitivity, droop
    Free: CdA, m0, and any regulator parameter set to null in the config.
    The tank mass only fixes the PRODUCT CdA * p_out; the regulator gauge readings are fitted
    simultaneously and are what separate CdA from the outlet-pressure level.
    regulator_gauge: full  -> every gauge reading is fitted (gauge sets level AND trend of p_out)
                     level -> only the mean gauge reading is fitted (trend of p_out from the tank mass)

Stage 2 -- FullFlow wall heat.
    FullFlow predicts T itself, so the wall-heat model parameters are fitted to make FullFlow's
    tank T match the measured T (fast ODE twin for the start, then FullFlow refinement).
    Default model: power law q = C*(T_wall - T)^n. On IMG3170 it fits T to the 0.1 K data
    resolution with n ~ 0.5 -- the signature of transient conduction out of the steel wall
    (natural convection, n = 4/3, cannot reproduce the linear T trace). Then one FullFlow run
    with everything fitted is compared against p, T, p_reg and mdot.

Residuals are taken at the raw sample times. A robust (soft-L1) loss down-weights gauge outliers.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import least_squares

from sizer.config import GAL, MM, PSI
from sizer.fluids import supply_line as sl
from sizer.fluids.blowdown import RegulatorSpec, TankSpec, power_law_heat, simulate
from sizer.fluids.test_fit import PRESSURE_UNITS, TIME_UNITS
from sizer.interfaces import FluidsTrace

R_AIR, G_AIR = 287.05, 1.4
CP_AIR = G_AIR * R_AIR / (G_AIR - 1)
CV_AIR = CP_AIR - R_AIR
G_PER_S = 1e-3  # kg/s


@dataclass
class RegulatedData:
    time: np.ndarray            # s, every row of the file (deduplicated, sorted)
    t_tank: np.ndarray          # s, rows with a tank pressure reading
    p_tank: np.ndarray          # Pa abs
    t_reg: np.ndarray           # s, rows with a regulated reading
    p_reg: np.ndarray           # Pa abs
    t_temp: np.ndarray          # s, rows with a tank temperature reading
    T_tank: np.ndarray          # K
    extra: dict                 # other columns in the file, keyed by name


@dataclass
class Setup:
    volume: float               # m^3
    T0: float                   # K, measured gas temperature at t = 0 (also the wall temperature)
    wall_area: float            # m^2
    heat_model: str             # power | natural | constant
    hA: float                   # W/K (heat_model = constant)
    reg: dict                   # test_data.regulated_blowdown.regulator (null = fit)
    gauge_mode: str             # full | level
    p_amb: float
    duration: float             # s
    rate: float                 # Hz


@dataclass
class HoseFit:
    cda_m2: float
    regulator: RegulatorSpec
    m0: float                   # kg, tank mass at t = 0
    p0: float                   # Pa abs, tank pressure at t = 0 (from m0 and measured T0)
    values: dict                # stage-1 free parameters (config units)
    sigmas: dict                # their 1-sigma
    mass_rms: float             # kg, stage 1
    reg_rms: float              # Pa, stage 1
    heat: dict                  # fitted wall-heat parameters (FullFlow)
    heat_ode: dict              # same, from the ODE twin
    trace: FluidsTrace          # FullFlow run with everything fitted (10 Hz grid)
    alternatives: dict          # stage-1 refits with constrained regulators, for comparison

    @property
    def cda_mm2(self) -> float:
        return self.cda_m2 / MM**2


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def _num(s) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def load_regulated_csv(tcfg: dict, p_amb: float) -> RegulatedData:
    path = Path(tcfg["csv"])
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} is empty")
    cols = {k: tcfg[k] for k in ("time_column", "tank_pressure_column", "regulated_pressure_column",
                                 "tank_temperature_column")}
    for c in cols.values():
        if c not in rows[0]:
            raise KeyError(f"Column '{c}' not in {path}. Available: {list(rows[0])}")
    # Duplicate time stamps: keep the last row (the file repeats a few rows at the end).
    by_t = {}
    for r in rows:
        t = _num(r[cols["time_column"]])
        if not math.isnan(t):
            by_t[t * TIME_UNITS[tcfg["time_units"]]] = r
    t_all = np.array(sorted(by_t))
    scale, gauge = PRESSURE_UNITS[tcfg["pressure_units"]]

    def column(name):
        return np.array([_num(by_t[t].get(name)) for t in t_all])

    def series(name, to_si):
        v = to_si(column(name))
        ok = ~np.isnan(v)
        return t_all[ok], v[ok]

    to_pa = lambda v: v * scale + (p_amb if gauge else 0.0)  # noqa: E731
    t_tank, p_tank = series(cols["tank_pressure_column"], to_pa)
    t_reg, p_reg = series(cols["regulated_pressure_column"], to_pa)
    t_off = {"C": 273.15, "K": 0.0}[tcfg.get("temperature_units", "C")]
    t_temp, T_tank = series(cols["tank_temperature_column"], lambda v: v + t_off)
    extra = {c: column(c) for c in rows[0] if c not in cols.values()}
    return RegulatedData(t_all, t_tank, p_tank, t_reg, p_reg, t_temp, T_tank, extra)


def setup_from_cfg(cfg: dict, data: RegulatedData) -> Setup:
    tcfg = cfg["test_data"]["regulated_blowdown"]
    n = int(tcfg["tank_count"])
    heat = tcfg["wall_heat"]
    rate = float(cfg["run"]["sample_rate_hz"])
    return Setup(volume=n * float(tcfg["tank_volume_each_gal"]) * GAL,
                 T0=float(np.interp(0.0, data.t_temp, data.T_tank)),
                 wall_area=n * float(heat["wall_area_m2_each"]), heat_model=heat["model"],
                 hA=n * float(heat.get("hA_w_per_k_each") or 0.0), reg=dict(tcfg["regulator"]),
                 gauge_mode=tcfg.get("regulator_gauge", "full"),
                 p_amb=float(cfg["ambient"]["pressure_pa"]),
                 duration=round(float(data.time[-1]) * rate) / rate, rate=rate)


def real_density(p, T) -> np.ndarray:
    import CoolProp.CoolProp as CP
    return np.array([CP.PropsSI("D", "P", float(a), "T", float(b), "Air")
                     for a, b in zip(np.atleast_1d(p), np.atleast_1d(T))])


def real_pressure(rho: float, T: float) -> float:
    import CoolProp.CoolProp as CP
    return float(CP.PropsSI("P", "D", rho, "T", T, "Air"))


def tank_mass_data(data: RegulatedData, s: Setup) -> np.ndarray:
    """Measured tank mass [kg] at the tank-pressure sample times (real-gas density from measured p, T)."""
    return real_density(data.p_tank, np.interp(data.t_tank, data.t_temp, data.T_tank)) * s.volume


def segment_flow(t, m, seg_s=5.0):
    """Mass flow -dm/dt from a straight-line fit per time segment: (centres, mdot, 1-sigma)."""
    n = max(1, int(round((t[-1] - t[0]) / seg_s)))
    edges = np.linspace(t[0], t[-1] + 1e-9, n + 1)
    tc, md, sg = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (t >= lo) & (t < hi)
        if sel.sum() < 5:
            continue
        coef, cov = np.polyfit(t[sel], m[sel], 1, cov=True)
        tc.append(float(np.mean(t[sel])))
        md.append(-coef[0])
        sg.append(float(np.sqrt(cov[0, 0])))
    return np.array(tc), np.array(md), np.array(sg)


def _scatter(y) -> float:
    """Point-to-point noise of a series (robust to the trend)."""
    d = np.diff(y)
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2)


# -----------------------------------------------------------------------------
# Stage 1: direct fit of CdA + regulator to the measured tank mass and regulator gauge
# -----------------------------------------------------------------------------
REG_PARAMS = {  # name -> (config key, config units -> SI, initial guess, bounds) in config units
    "setpoint": ("setpoint_psig", lambda v, pa: v * PSI + pa, 125.0, (0.0, 1000.0)),
    "inlet_sensitivity": ("inlet_sensitivity", lambda v, pa: v, 0.0, (-2.0, 2.0)),
    "droop": ("droop_psi_per_g_s", lambda v, pa: v * PSI / G_PER_S, 0.0, (0.0, 100.0)),
}


def outlet_and_flow(reg: RegulatorSpec, cda: float, p_in, T, p_amb: float):
    """Regulator outlet pressure and hose flow, solved together (outlet depends on flow when drooping)."""
    p_in, T = np.broadcast_arrays(np.asarray(p_in, float), np.asarray(T, float))
    mdot = np.zeros_like(p_in)
    for _ in range(40 if reg.droop > 0 else 1):
        cmd = reg.setpoint + reg.inlet_sensitivity * (p_in - reg.reference_inlet) - reg.droop * mdot
        p_out = np.minimum(cmd, p_in - reg.dropout_dp)
        new = sl.orifice_mass_flow(cda, p_out, T, p_amb, G_AIR, R_AIR)
        mdot = 0.5 * (new + mdot) if reg.droop > 0 else new  # damped fixed point when drooping
    return p_out, mdot


def fit_stage1(data: RegulatedData, s: Setup, m_data: np.ndarray, fixed: dict | None = None,
               gauge_mode: str | None = None) -> dict:
    """Fit CdA, m0 and the regulator parameters left null in the config (unless given in `fixed`)."""
    reg_cfg = {**s.reg, **(fixed or {})}
    gauge_mode = gauge_mode or s.gauge_mode
    if gauge_mode not in ("full", "level"):
        raise ValueError(f"regulator_gauge must be 'full' or 'level', got '{gauge_mode}'")
    free = [k for k, (key, *_) in REG_PARAMS.items() if reg_cfg.get(key) is None]
    p_ref = float(reg_cfg["reference_inlet_psig"]) * PSI + s.p_amb

    # Regulator inlet = smoothed tank pressure (cubic in time; the gauge readings are too noisy raw).
    p_coef = np.polyfit(data.t_tank, data.p_tank, 3)
    grid = np.unique(np.concatenate([[0.0], data.t_tank]))
    T_grid = np.interp(grid, data.t_temp, data.T_tank)
    T_reg = np.interp(data.t_reg, data.t_temp, data.T_tank)
    sig_m = max(_scatter(m_data), 1e-4)
    sig_r = max(_scatter(data.p_reg), 0.5 * PSI)

    def spec(x) -> RegulatorSpec:
        vals = {k: REG_PARAMS[k][1](x[2 + i], s.p_amb) for i, k in enumerate(free)}
        for k, (key, conv, *_) in REG_PARAMS.items():
            vals.setdefault(k, conv(float(reg_cfg[key]), s.p_amb) if k not in free else None)
        return RegulatorSpec(setpoint=vals["setpoint"], reference_inlet=p_ref,
                             inlet_sensitivity=vals["inlet_sensitivity"], droop=vals["droop"],
                             dropout_dp=float(reg_cfg.get("dropout_dp_psi") or 0.0) * PSI)

    def predict(x):
        reg, cda = spec(x), x[0] * MM**2
        _, mdot = outlet_and_flow(reg, cda, np.polyval(p_coef, grid), T_grid, s.p_amb)
        m = x[1] - cumulative_trapezoid(mdot, grid, initial=0.0)
        p_out_gauge, _ = outlet_and_flow(reg, cda, np.polyval(p_coef, data.t_reg), T_reg, s.p_amb)
        return np.interp(data.t_tank, grid, m), p_out_gauge

    def residual(x):
        m, pr = predict(x)
        if gauge_mode == "full":
            r_gauge = (pr - data.p_reg) / sig_r
        else:  # mean level only, with the standard error of the mean
            r_gauge = [(np.mean(pr) - np.mean(data.p_reg)) / (sig_r / math.sqrt(len(pr)))]
        return np.concatenate([(m - m_data) / sig_m, r_gauge])

    # Initial guess: mean flow from the mass slope at the median gauge outlet pressure.
    mdot0 = -np.polyfit(data.t_tank, m_data, 1)[0]
    F = float(sl.choked_mass_flow(1.0, 1.0, float(np.mean(data.T_tank))))
    x0 = [mdot0 / (float(np.median(data.p_reg)) * F) / MM**2, float(m_data[0])] + [REG_PARAMS[k][2] for k in free]
    if "setpoint" in free:
        x0[2 + free.index("setpoint")] = (float(np.median(data.p_reg)) - s.p_amb) / PSI
    lo = [0.05, 0.0] + [REG_PARAMS[k][3][0] for k in free]
    hi = [200.0, 10 * float(m_data[0])] + [REG_PARAMS[k][3][1] for k in free]
    sol = least_squares(residual, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, diff_step=1e-6,
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    try:
        s2 = max(2 * sol.cost / max(len(sol.fun) - len(sol.x), 1), 1.0)
        sig = np.sqrt(np.diag(np.linalg.inv(sol.jac.T @ sol.jac) * s2))
    except np.linalg.LinAlgError:
        sig = np.full(len(sol.x), np.nan)
    m_fit, pr_fit = predict(sol.x)
    names = ["cda_mm2", "m0_kg"] + [REG_PARAMS[k][0] for k in free]
    return dict(cda=sol.x[0] * MM**2, m0=float(sol.x[1]), reg=spec(sol.x), free=free, gauge_mode=gauge_mode,
                sigmas=dict(zip(names, map(float, sig))), values=dict(zip(names, map(float, sol.x))),
                mass_rms=float(np.sqrt(np.mean((m_fit - m_data) ** 2))),
                reg_rms=float(np.sqrt(np.mean((pr_fit - data.p_reg) ** 2))))


# -----------------------------------------------------------------------------
# Stage 2: wall heat model calibrated to the measured gas temperature
# -----------------------------------------------------------------------------
# Each heat model: (parameter names, initial guess, lower bounds, upper bounds)
HEAT_PARAMS = {
    "power": (["power_c", "power_n"], [20.0, 0.6], [0.0, 0.05], [5000.0, 2.0]),
    "natural": (["h_scale"], [1.0], [0.0], [20.0]),
    "constant": (["hA"], [10.0], [0.0], [5000.0]),
}


def _k_air(T):
    return 0.02414 * (T / 273.15) ** 1.5 * (273.15 + 194.4) / (T + 194.4)


def natural_convection_h(T_wall, T, rho, L):
    """Same correlation as FullFlow's NaturalConvection, with ideal-gas air properties."""
    mu, k = sl.sutherland_mu(T), _k_air(T)
    Ra = 9.80665 * (1 / T) * abs(T_wall - T) * L**3 * rho**2 / mu**2 * (CP_AIR * mu / k)
    Nu = 0.13 * Ra**0.33 if Ra >= 1e9 else 0.59 * Ra**0.25
    return Nu * k / L


def wall_heat(s: Setup, heat: dict, T: float, m: float) -> float:
    """Heat into the gas [W] for the ODE twin (mirrors blowdown.simulate's heat models)."""
    dT = s.T0 - T
    if s.heat_model == "power":
        return float(power_law_heat(heat["power_c"], heat["power_n"], dT))
    if s.heat_model == "natural":
        return heat["h_scale"] * natural_convection_h(s.T0, T, m / s.volume, s.volume ** (1 / 3)) * s.wall_area * dT
    return heat["hA"] * dT


def simulate_fast_T(cda: float, reg: RegulatorSpec, m0: float, s: Setup, heat: dict, t_eval: np.ndarray):
    """ODE twin of the FullFlow network (ideal gas). Returns tank T at t_eval."""
    V = s.volume

    def rhs(_, y):
        m, T = y
        _, mdot = outlet_and_flow(reg, cda, m * R_AIR * T / V, T, s.p_amb)
        mdot = float(mdot)
        return [-mdot, (-mdot * R_AIR * T + wall_heat(s, heat, T, m)) / (m * CV_AIR)]

    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), [m0, s.T0], t_eval=t_eval, method="LSODA",
                    rtol=1e-8, atol=[1e-9, 1e-6], max_step=0.25)
    return sol.y[1]


def run_fullflow(cda: float, reg: RegulatorSpec, p0: float, s: Setup, heat: dict) -> FluidsTrace:
    tank = TankSpec(volume=s.volume, p0=p0, T0=s.T0, hA=heat.get("hA", 0.0), T_wall=s.T0, heat_model=s.heat_model,
                    wall_area=s.wall_area, h_scale=heat.get("h_scale", 1.0), power_c=heat.get("power_c", 0.0),
                    power_n=heat.get("power_n", 1.0))
    return simulate(tank, {"model": "cda", "cda": {"cda_mm2": cda / MM**2}}, s.p_amb, s.duration, s.rate,
                    nozzle=None, gas_model="real", regulator=reg)


def fit_heat(data: RegulatedData, s: Setup, cda, reg, m0, p0, log=print) -> tuple[dict, dict]:
    """Fit the wall-heat parameters so the tank T matches the measured T: ODE twin, then FullFlow."""
    names, x0, lo, hi = HEAT_PARAMS[s.heat_model]
    grid = np.unique(np.concatenate([[0.0], data.t_temp]))
    as_dict = lambda x: dict(zip(names, map(float, x)))  # noqa: E731

    def res_fast(x):
        return np.interp(data.t_temp, grid, simulate_fast_T(cda, reg, m0, s, as_dict(x), grid)) - data.T_tank

    x_ode = least_squares(res_fast, x0, bounds=(lo, hi), diff_step=1e-4).x
    log(f"  ODE twin: {as_dict(x_ode)}  T RMS {np.sqrt(np.mean(res_fast(x_ode) ** 2)):.3f} K")

    cache = {}

    def res_ff(x):
        key = tuple(np.round(x, 8))
        if key not in cache:
            tr = run_fullflow(cda, reg, p0, s, as_dict(key))
            cache[key] = np.interp(data.t_temp, tr.time, tr.tank_temperature) - data.T_tank
            log(f"    FullFlow {as_dict(key)} -> T RMS {np.sqrt(np.mean(cache[key] ** 2)):.3f} K")
        return cache[key]

    x_ff = least_squares(res_ff, x_ode, bounds=(lo, hi), diff_step=1e-3, xtol=1e-3, ftol=1e-4, max_nfev=12).x
    return as_dict(x_ff), as_dict(x_ode)


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------
def fit_hose_cda(data: RegulatedData, s: Setup, log=print) -> HoseFit:
    m_data = tank_mass_data(data, s)
    log("stage 1: CdA + regulator from measured tank mass (p, T) and regulator gauge ...")
    st1 = fit_stage1(data, s, m_data)
    for k, v in st1["values"].items():
        log(f"  {k:<22} {v:10.4f}  +/- {st1['sigmas'][k]:.4f}")

    # Comparison refits on the same data: other gauge treatment, and an ideal (constant-outlet) regulator.
    other = "level" if s.gauge_mode == "full" else "full"
    alts = {f"regulator_gauge_{other}": fit_stage1(data, s, m_data, gauge_mode=other),
            "ideal_regulator": fit_stage1(data, s, m_data, fixed={"inlet_sensitivity": 0.0, "droop_psi_per_g_s": 0.0})}
    for name, a in alts.items():
        log(f"  alternative {name:<24} CdA = {a['cda'] / MM**2:.3f} mm^2, inlet_sensitivity = "
            f"{a['reg'].inlet_sensitivity:.3f}, mass RMS {a['mass_rms'] * 1e3:.1f} g, gauge RMS {a['reg_rms'] / PSI:.2f} psi")

    cda, reg, m0 = st1["cda"], st1["reg"], st1["m0"]
    p0 = real_pressure(m0 / s.volume, s.T0)
    log(f"stage 2: wall heat model '{s.heat_model}' from measured gas temperature ...")
    heat, heat_ode = fit_heat(data, s, cda, reg, m0, p0, log)
    log("final FullFlow run ...")
    trace = run_fullflow(cda, reg, p0, s, heat)
    return HoseFit(cda_m2=cda, regulator=reg, m0=m0, p0=p0, values=st1["values"], sigmas=st1["sigmas"],
                   mass_rms=st1["mass_rms"], reg_rms=st1["reg_rms"], heat=heat, heat_ode=heat_ode,
                   trace=trace, alternatives=alts)
