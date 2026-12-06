"""Design search: maximise turbine shaft energy over the run, in one global optimisation.

Every design variable and its range lives in search.yaml (`parameters:`).

How it works (built to finish the whole space in a few minutes):
  1. Blowdown grid. Keys under fluids. / ambient. / run. change the FullFlow blowdown
     (~5-10 s each). Their grid (discrete values x n points per continuous range) is
     run once, in parallel, and cached on disk (results/.cache), so later searches with
     the same fluids inputs skip it.
  2. One differential-evolution run over ALL parameters at once (blowdown + turbine).
     Continuous blowdown parameters (e.g. total nozzle throat area) are continuous for
     the optimiser: their trace is linearly interpolated between neighbouring grid
     blowdowns. Discrete ones (tank count) pick their exact grid trace.
  3. The best design is re-run with an EXACT blowdown at its own values and reported.

Stops at optimizer.maxiter generations, at convergence (tol), or after
optimizer.time_limit_s seconds, whichever comes first.

Objective = turbine shaft energy for turbine.objective. Designs breaking
turbine.limits are penalised: score = E / (1.25 + 10*violation).

Parameter specs:
  {min: a, max: b}                 continuous
  {min: a, max: b, integer: true}  integer
  {values: [..]}                   discrete set
  blowdown-side {min, max} also takes n (grid points for interpolation, default 7).
"""
from __future__ import annotations

import csv
import dataclasses
import itertools
import multiprocessing as mp
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import differential_evolution
from tqdm.auto import tqdm

from sizer import turbine
from sizer.config import get_path, with_overrides
from sizer.fluids import run_blowdown
from sizer.interfaces import FluidsTrace
from sizer.pipeline import CaseResult, fluids_cache_path, run_case_with_trace
from sizer.turbine.map import objective_energy, turbine_energy_metrics

BLOWDOWN_PREFIXES = ("fluids.", "ambient.", "run.")
TRACE_ARRAYS = ("tank_pressure", "tank_temperature", "inlet_total_pressure", "inlet_total_temperature",
                "mass_flow", "isentropic_enthalpy_drop")


@dataclass
class Param:
    key: str
    spec: dict

    @property
    def is_blowdown(self) -> bool:
        return self.key.startswith(BLOWDOWN_PREFIXES)

    @property
    def is_integer(self) -> bool:
        return bool(self.spec.get("integer", False))

    @property
    def is_continuous(self) -> bool:
        return "values" not in self.spec and not self.is_integer

    def grid(self) -> list:
        """Blowdown grid points (continuous ranges get n points for interpolation)."""
        if "values" in self.spec:
            return list(self.spec["values"])
        if self.is_integer:
            return list(range(int(self.spec["min"]), int(self.spec["max"]) + 1))
        return [float(v) for v in np.linspace(self.spec["min"], self.spec["max"], int(self.spec.get("n", 7)))]

    # Optimiser encoding: discrete sets are optimised over their index.
    def bounds(self) -> tuple[float, float]:
        if "values" in self.spec:
            return 0.0, float(len(self.spec["values"]) - 1)
        return float(self.spec["min"]), float(self.spec["max"])

    def integrality(self) -> bool:
        return not self.is_continuous

    def decode(self, x: float):
        if "values" in self.spec:
            return self.spec["values"][int(round(x))]
        return int(round(x)) if self.is_integer else float(x)


def parse_params(search_cfg: dict) -> tuple[list[Param], list[Param]]:
    params = [Param(k, v) for k, v in (search_cfg["parameters"] or {}).items()]
    return [p for p in params if p.is_blowdown], [p for p in params if not p.is_blowdown]


def validate_keys(cfg: dict, search_cfg: dict) -> None:
    from sizer.config import get_path
    missing = []
    for key in search_cfg["parameters"] or {}:
        try:
            get_path(cfg, key)
        except (KeyError, TypeError):
            missing.append(key)
    if missing:
        raise KeyError(f"search.yaml keys not found in config.yaml: {missing}")


# --- blowdown grid -------------------------------------------------------------------------
class TraceGrid:
    """Blowdown traces on the grid of blowdown-side parameters, with multilinear interpolation
    along continuous axes and exact lookup along discrete ones."""

    def __init__(self, outer: list[Param], traces: dict[tuple, FluidsTrace]):
        self.outer, self.traces = outer, traces
        self.axes = [p.grid() for p in outer]

    @staticmethod
    def _axis_weights(p: Param, axis: list, value) -> list[tuple[int, float]]:
        if not p.is_continuous:
            return [(axis.index(value), 1.0)]
        v = float(np.clip(value, axis[0], axis[-1]))
        j = int(np.clip(np.searchsorted(axis, v) - 1, 0, len(axis) - 2))
        w = (v - axis[j]) / (axis[j + 1] - axis[j])
        return [(j, 1.0 - w), (j + 1, w)]

    def get(self, values: dict) -> FluidsTrace:
        if not self.outer:
            return self.traces[()]
        per_axis = [self._axis_weights(p, ax, values[p.key]) for p, ax in zip(self.outer, self.axes)]
        corners = []
        for combo in itertools.product(*per_axis):
            w = float(np.prod([c[1] for c in combo]))
            if w > 0:
                corners.append((tuple(ax[c[0]] for ax, c in zip(self.axes, combo)), w))
        if len(corners) == 1:
            return self.traces[corners[0][0]]
        ref = self.traces[max(corners, key=lambda c: c[1])[0]]
        mix = {name: sum(w * getattr(self.traces[k], name) for k, w in corners) for name in TRACE_ARRAYS}
        mix["nozzle_throat_area"] = sum(w * self.traces[k].nozzle_throat_area for k, w in corners)
        meta = dict(ref.meta)
        for mk, mv in ref.meta.items():
            if isinstance(mv, (int, float, np.ndarray)) and not isinstance(mv, bool):
                try:
                    meta[mk] = sum(w * self.traces[k].meta[mk] for k, w in corners)
                except (KeyError, TypeError, ValueError):
                    pass
        return dataclasses.replace(ref, meta=meta, **mix)


def _blowdown_job(item):
    combo, cfg = item
    return combo, run_blowdown(cfg)


def build_trace_grid(cfg: dict, outer: list[Param], n_workers: int) -> TraceGrid:
    traces, todo, paths = {}, [], {}
    for combo in itertools.product(*[p.grid() for p in outer]):
        gcfg = with_overrides(cfg, {p.key: v for p, v in zip(outer, combo)})
        paths[combo] = fluids_cache_path(gcfg)
        if paths[combo].exists():
            traces[combo] = pickle.loads(paths[combo].read_bytes())
        else:
            todo.append((combo, gcfg))
    print(f"Blowdown grid: {len(traces) + len(todo)} point(s) over {[p.key for p in outer]} "
          f"({len(traces)} cached, {len(todo)} to run)")
    if todo:
        with mp.get_context("spawn").Pool(min(n_workers, len(todo)), initializer=_init_worker) as pool:
            for combo, tr in tqdm(pool.imap_unordered(_blowdown_job, todo), total=len(todo),
                                  desc="blowdown grid", unit="run"):
                traces[combo] = tr
                paths[combo].parent.mkdir(parents=True, exist_ok=True)
                paths[combo].write_bytes(pickle.dumps(tr))
    return TraceGrid(outer, traces)


# --- optimiser workers (module level so they pickle to subprocesses) ---------------------
_W: dict = {}


def _init_worker() -> None:
    """One thread per process: the pool already uses every core."""
    import os
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import warnings
    warnings.filterwarnings("ignore")


def _init_eval_worker(cfg: dict, params: list[Param], grid: TraceGrid, time_limit_s: float | None) -> None:
    """Each worker gets the config, parameter list and trace grid ONCE (not per evaluation)."""
    _init_worker()
    _W.update(cfg=cfg, params=params, grid=grid, time_limit_s=time_limit_s)
    # Warm-up: the first RocketTurbines call in a process loads the loss-model tables and CoolProp
    # (~1-5 s). Do it here, untimed, so no real design evaluation pays for it.
    try:
        values = {p.key: get_path(cfg, p.key) for p in params}
        score_design(cfg, values, grid.get(values), None)
    except Exception:  # noqa: BLE001 - warm-up only
        pass


def decode(params: list[Param], x) -> dict:
    return {p.key: p.decode(v) for p, v in zip(params, x)}


FAILED_SCORE = 1e3                       # RocketTurbines could not size it (or it crashed / timed out)


def score_design(cfg: dict, values: dict, trace: FluidsTrace, time_limit_s: float | None = None) -> float:
    """Score to MINIMISE.
        feasible design    -> -energy [J]        (always < 0)
        breaks a limit     -> +total violation   (always > 0: can never beat a feasible design, but
                                                  still tells the optimiser which way is less bad)
        cannot be sized    -> FAILED_SCORE
    time_limit_s caps the turbine solve (designs that need longer are treated as failed)."""
    case_cfg = with_overrides(cfg, values)
    try:
        design = turbine.design_turbine(case_cfg, trace, time_limit_s=time_limit_s)
        if design.shaft_power <= 0:
            if design.geometry.get("precheck"):        # far outside a limit: score by how far
                return 1.0 + float(design.geometry["violation"])
            return FAILED_SCORE
        shaft = turbine.build_shaft_model(case_cfg, trace, design)
        energy = objective_energy(turbine_energy_metrics(shaft), case_cfg["turbine"].get("objective", "design_rpm"))
    except ImportError:
        raise                            # missing package = broken environment, not a bad design
    except Exception:  # noqa: BLE001 - a crashing design is just a bad design
        return FAILED_SCORE
    if design.feasible:
        return -energy
    return 1.0 + float(design.geometry.get("violation", 1.0))   # rejected


def _score_worker(x: np.ndarray) -> float:
    values = decode(_W["params"], x)
    return score_design(_W["cfg"], values, _W["grid"].get(values), _W.get("time_limit_s"))


class _LoggingMap:
    """map() for differential_evolution: chunked pool map that also records every evaluation."""

    def __init__(self, pool, n_workers: int):
        self.pool, self.n_workers, self.log = pool, n_workers, []

    def __call__(self, func, iterable):
        xs = [np.asarray(x, dtype=float) for x in iterable]
        scores = self.pool.map(func, xs, chunksize=max(1, len(xs) // (self.n_workers * 4)))
        self.log.extend(zip(xs, scores))
        return scores


# --- driver ------------------------------------------------------------------------------
def run_search(cfg: dict, search_cfg: dict, out_dir: Path) -> tuple[list[dict], CaseResult | None]:
    """cfg = base problem (config.yaml); search_cfg = ranges + optimizer (search.yaml)."""
    validate_keys(cfg, search_cfg)
    outer, inner = parse_params(search_cfg)
    params = outer + inner
    opt = search_cfg["optimizer"]
    n_workers = mp.cpu_count() if int(opt.get("workers", -1)) < 0 else int(opt["workers"])
    time_limit = float(opt.get("time_limit_s") or np.inf)
    maxiter = int(opt.get("maxiter", 200))
    eval_limit = float(opt.get("eval_time_limit_s") or 0) or None
    t_start = time.time()

    grid = build_trace_grid(cfg, outer, n_workers)
    popsize = int(opt.get("popsize", 10))
    print(f"Optimising {len(params)} parameters with differential evolution: population "
          f"{popsize * len(params)}, {n_workers} workers, stop at {maxiter} generations or "
          f"{time_limit:.0f} s total; each design capped at "
          f"{f'{eval_limit:g} s' if eval_limit else 'no limit'}")

    with mp.get_context("spawn").Pool(n_workers, initializer=_init_eval_worker,
                                      initargs=(cfg, params, grid, eval_limit)) as pool:
        mapper = _LoggingMap(pool, n_workers)
        bar = tqdm(total=maxiter, desc="optimiser", unit="gen")
        t_opt = time.time()

        def callback(xk, convergence=0.0):
            feas = [s for _, s in mapper.log if s < 0]
            best = -min(feas) / 1e3 if feas else float("nan")
            bar.update(1)
            bar.set_postfix(best_feasible_kJ=f"{best:.2f}", feasible=len(feas), evals=len(mapper.log))
            return (time.time() - t_start) > time_limit

        res = differential_evolution(
            _score_worker, bounds=[p.bounds() for p in params],
            integrality=[p.integrality() for p in params], popsize=popsize, maxiter=maxiter,
            tol=float(opt.get("tol", 1e-3)), seed=opt.get("seed"), init="latinhypercube",
            mutation=tuple(opt.get("mutation", (0.5, 1.0))), recombination=float(opt.get("recombination", 0.7)),
            polish=False, updating="deferred", workers=mapper, callback=callback)
        bar.close()
    dt_opt = max(time.time() - t_opt, 1e-9)
    n_eval = len(mapper.log)
    print(f"  {n_eval} designs evaluated in {dt_opt:.0f} s ({n_eval / dt_opt:.0f}/s); stop: {res.message}")

    # Every evaluation, best first -> search.csv
    rows = [{**decode(params, x), "feasible": s < 0, "energy_kJ": -s / 1e3 if s < 0 else 0.0,
             "violation": 0.0 if s < 0 else (s - 1.0 if s < FAILED_SCORE else float("nan"))}
            for x, s in sorted(mapper.log, key=lambda e: e[1])]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "search.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Best design = best FEASIBLE one, confirmed with an exact blowdown at its own blowdown-side values
    # (the search interpolated between grid blowdowns). If it fails there, try the next best.
    feasible = sorted([(sc, x) for x, sc in mapper.log if sc < 0], key=lambda e: e[0])
    print(f"  {len(feasible)} of {n_eval} designs met every limit")
    case = None
    for rank, (sc, x) in enumerate(feasible[:10], 1):
        vals = decode(params, x)
        cand_cfg = with_overrides(cfg, vals)
        if all(vals[p.key] in p.grid() for p in outer):
            trace = grid.get(vals)
        else:
            print(f"Checking candidate #{rank} ({-sc / 1e3:.3f} kJ) with an exact blowdown:")
            trace = run_blowdown(cand_cfg, progress=True)
        cand = run_case_with_trace(cand_cfg, trace)
        if cand.design.feasible:
            case = cand
            print(f"  best design: {-sc / 1e3:.3f} kJ in the search -> {cand.score_j / 1e3:.3f} kJ exact (feasible)")
            break
        print(f"  candidate #{rank} breaks a limit with the exact blowdown ({cand.design.message}); next")
    print(f"Search total: {time.time() - t_start:.0f} s")
    if case is not None:
        (out_dir / "best_config.yaml").write_text(yaml.safe_dump(case.cfg, sort_keys=False), encoding="utf-8")
    return rows, case                    # None if no design met every limit
