"""Full-factorial sweep over any dotted config keys listed under `sweep:`."""
from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np

from sizer.config import with_overrides
from sizer.pipeline import CaseResult, run_case


def expand_values(spec) -> list:
    if isinstance(spec, dict) and "linspace" in spec:
        start, stop, n = spec["linspace"]
        return [float(v) for v in np.linspace(start, stop, int(n))]
    if isinstance(spec, list):
        return spec
    return [spec]


def run_sweep(cfg: dict, out_dir: Path) -> tuple[list[dict], CaseResult | None]:
    spec = cfg.get("sweep") or {}
    keys = list(spec)
    grids = [expand_values(spec[k]) for k in keys]
    # Put fluids keys first so the expensive blowdown cache is reused in order.
    combos = list(itertools.product(*grids))
    print(f"Sweep: {len(combos)} cases over {keys}")

    rows, best = [], None
    for i, combo in enumerate(combos, 1):
        overrides = dict(zip(keys, combo))
        case = run_case(with_overrides(cfg, overrides))
        row = {**overrides, **case.summary()}
        rows.append(row)
        flag = "" if case.design.feasible else f"  [infeasible: {case.design.message[:60]}]"
        print(f"  [{i}/{len(combos)}] {overrides} -> {row['energy_kJ']:.2f} kJ{flag}")
        if case.design.feasible and (best is None or case.score_j > best.score_j):
            best = case

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sweep.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, best
