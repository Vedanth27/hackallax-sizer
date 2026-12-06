"""Search generator x gear ratio x load resistance for the most scored energy.

R is a continuous variable here. The realizable resistor network is chosen
afterwards from Design.r_window, the range of R that stays within 0.5 % of the
best energy at the chosen gear ratio.

Entry point for the turbine sizer's own loop:

    from gensizer import best_electrical
    score = best_electrical(turbine).best.energy   # J into the load over 30 s
"""
from dataclasses import dataclass, field

import numpy as np

from .drivetrain import Drivetrain
from .generator import CATALOG
from .sim import simulate
from .turbine import RPM


@dataclass(frozen=True)
class Limits:
    t_coupling: float = 12.0  # N m at the generator input incl. start-up (team structural limit)
    fuse: float = 10.0        # A, fast-acting fuse at the generator
    v_margin: float = 1.0     # allowed peak back-EMF / rated voltage
    i_overload: float = 1.0   # allowed peak current / continuous rating


@dataclass
class Design:
    generator: str
    R: float                  # ohm (continuous; pick the network from r_window)
    N: float                  # gear ratio, turbine rpm / generator rpm
    energy: float             # J into the load over the run
    peak_1s: float            # W
    feasible: bool
    violated: list            # names of the limits broken, empty if feasible
    t_coupling_peak: float    # N m
    v_peak: float             # V across the load
    i_peak: float             # A
    rpm_gen_peak: float
    rpm_turb_peak: float
    ke_end: float             # J left spinning at the end (never scored)
    losses: dict              # J: turbine work, gearbox, no-load, brush, copper
    r_window: tuple = None    # (R_low, R_high) within 0.5 % of best energy at this N
    robust: dict = field(default_factory=dict)  # torque scale -> (energy J, feasible)


@dataclass
class Report:
    designs: list             # best Design per generator, best first
    curves: dict              # generator name -> {"R": [...], "energy": [...]} at its best N

    @property
    def best(self):
        return self.designs[0]

    def summary(self):
        lines = [f"{'generator':24s} {'R ohm':>6s} {'gear':>6s} {'E kJ':>6s} {'P1s W':>6s} "
                 f"{'V':>5s} {'A':>5s} {'N m':>5s} {'gen rpm':>7s} {'R window':>12s} "
                 f"{'E at -20/+20 % torque':>22s}  limits"]
        for d in self.designs:
            win = f"{d.r_window[0]:.1f}-{d.r_window[1]:.1f}" if d.r_window else "-"
            rob = " / ".join(f"{e / 1e3:.2f}{'' if ok else '!'}" for e, ok in d.robust.values())
            lines.append(
                f"{d.generator:24s} {d.R:6.1f} {d.N:6.2f} {d.energy / 1e3:6.2f} {d.peak_1s:6.0f} "
                f"{d.v_peak:5.0f} {d.i_peak:5.1f} {d.t_coupling_peak:5.1f} {d.rpm_gen_peak:7.0f} "
                f"{win:>12s} {rob:>22s}  {'ok' if d.feasible else 'BREAKS ' + ', '.join(d.violated)}")
        return "\n".join(lines)


def _checks(res, gen, turbine, limits):
    """Each limit as a boolean array, True where it is respected."""
    return {
        "torque": res.t_coupling_peak <= limits.t_coupling,
        "voltage": res.emf_peak <= gen.v_rated * limits.v_margin,
        "current": res.i_peak <= min(limits.fuse, gen.i_cont * limits.i_overload),
        "turbine speed": res.rpm_turb_peak * RPM <= turbine.omega_max,
    }


def _feasible(res, gen, turbine, limits):
    ok = np.ones(res.energy.shape, bool)
    for arr in _checks(res, gen, turbine, limits).values():
        ok &= arr
    return ok


def evaluate(turbine, gen, R, N, drivetrain=None, limits=None, traces=False, **sim_kw):
    """Simulate one design point. Returns (Design, SimResult)."""
    limits = limits or Limits()
    res = simulate(turbine, gen, R, N, drivetrain, traces=traces, **sim_kw)
    violated = [name for name, ok in _checks(res, gen, turbine, limits).items() if not bool(ok)]
    design = Design(
        generator=gen.name, R=float(R), N=float(N), energy=float(res.energy),
        peak_1s=float(res.peak_1s), feasible=not violated, violated=violated,
        t_coupling_peak=float(res.t_coupling_peak), v_peak=float(res.v_peak),
        i_peak=float(res.i_peak), rpm_gen_peak=float(res.rpm_gen_peak),
        rpm_turb_peak=float(res.rpm_turb_peak), ke_end=float(res.ke_end),
        losses={"turbine_work": float(res.w_turbine), "gearbox": float(res.e_gearbox),
                "no_load": float(res.e_noload), "brush": float(res.e_brush),
                "copper": float(res.e_copper)})
    return design, res


def _axis(lo, hi, n):
    """Log-spaced search values, or the single value when the range is closed."""
    return np.array([float(lo)]) if hi <= lo else np.geomspace(lo, hi, n)


def _search(turbine, gen, drivetrain, limits, r_range, n_range, grid, refine, sim_kw,
            objective="energy"):
    """Coarse log grid over (R, N), then zoom around the best cell.

    objective is the SimResult field to maximise: "energy" or "peak_1s".
    A range with equal ends holds that variable fixed."""
    r = _axis(*r_range, grid)
    n = _axis(*n_range, grid)
    best = None
    for _ in range(refine + 1):
        rr, nn = np.meshgrid(r, n, indexing="ij")
        res = simulate(turbine, gen, rr, nn, drivetrain, **sim_kw)
        ok = _feasible(res, gen, turbine, limits)
        val = getattr(res, objective)
        score = np.where(ok, val, -np.inf) if ok.any() else val
        i, j = np.unravel_index(np.argmax(score), score.shape)
        cand = (bool(ok[i, j]), float(val[i, j]), float(r[i]), float(n[j]))
        if best is None or cand[:2] > best[:2]:
            best = cand
        r = _axis(r[max(i - 1, 0)], r[min(i + 1, r.size - 1)], grid)
        n = _axis(n[max(j - 1, 0)], n[min(j + 1, n.size - 1)], grid)
    return best[2], best[3]


def best_ratio(turbine, gen, R, drivetrain=None, limits=None, n_range=(2.0, 60.0),
               objective="energy", points=80, **sim_kw):
    """Gear ratio with the highest objective for a fixed load R, inside the limits.

    The whole range is scanned first, because a limit can split the allowed ratios
    into separate pieces; the search then zooms in around the best point."""
    drivetrain = drivetrain or Drivetrain()
    limits = limits or Limits()
    n = _axis(*n_range, points)
    res = simulate(turbine, gen, R, n, drivetrain, **sim_kw)
    ok = _feasible(res, gen, turbine, limits)
    val = getattr(res, objective)
    k = int(np.argmax(np.where(ok, val, -np.inf) if ok.any() else val))
    near = (float(n[max(k - 1, 0)]), float(n[min(k + 1, n.size - 1)]))
    return _search(turbine, gen, drivetrain, limits, (R, R), near, 16, 2, sim_kw, objective)[1]


def startup_torque(turbine, gen, R, N, drivetrain=None, duration=3.0):
    """Worst-case peak torque at the generator input during start-up, N m.

    The turbine rotor is given no inertia, so the whole stall torque (times gear
    ratio and gearbox efficiency) lands on the generator rotor at once. The real
    rotor's inertia only lowers this."""
    light = turbine.scaled()
    light.J = 0.0
    res = simulate(light, gen, R, N, drivetrain, dt=0.002, duration=duration)
    return float(res.t_coupling_peak)


def best_electrical(turbine, generators=None, drivetrain=None, limits=None,
                    r_range=(1.0, 100.0), n_range=None, grid=20, refine=2,
                    window_tol=0.005, robust_scales=(0.8, 1.2), dt=0.01,
                    duration=30.0, inertia_scale=1.0):
    """Best (R, N) for each generator, ranked by scored energy.

    n_range defaults to gear ratios that put the turbine's free speed between
    0.05x and 1.5x the generator's rated-voltage speed."""
    generators = generators or CATALOG
    drivetrain = drivetrain or Drivetrain()
    limits = limits or Limits()
    sim_kw = dict(dt=dt, duration=duration, inertia_scale=inertia_scale)
    designs, curves = [], {}
    for gen in generators:
        w_rated = gen.v_rated / gen.ke
        nr = n_range or (turbine.free_speed / (1.5 * w_rated), turbine.free_speed / (0.05 * w_rated))
        r_best, n_best = _search(turbine, gen, drivetrain, limits, r_range, nr, grid, refine, sim_kw)
        design, _ = evaluate(turbine, gen, r_best, n_best, drivetrain, limits, **sim_kw)

        # Energy against R at the chosen gear ratio: the gearbox is built first,
        # the resistor network is picked afterwards from this window.
        r_curve = np.geomspace(*r_range, 60)
        res = simulate(turbine, gen, r_curve, n_best, drivetrain, **sim_kw)
        ok = _feasible(res, gen, turbine, limits)
        near = ok & (res.energy >= (1 - window_tol) * design.energy)
        if near.any():
            design.r_window = (float(r_curve[near].min()), float(r_curve[near].max()))
        curves[gen.name] = {"R": r_curve.tolist(), "energy": res.energy.tolist(),
                            "feasible": ok.tolist()}

        for s in robust_scales:
            d, _ = evaluate(turbine.scaled(torque=s), gen, r_best, n_best, drivetrain, limits, **sim_kw)
            design.robust[s] = (d.energy, d.feasible)
        designs.append(design)

    designs.sort(key=lambda d: (d.feasible, d.energy), reverse=True)
    return Report(designs, curves)
