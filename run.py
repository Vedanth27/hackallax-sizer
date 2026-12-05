"""CLI entry point.

    python run.py                          # single case from config.yaml
    python run.py --sweep                  # grid sweep from the `sweep:` section
    python run.py --set turbine.rpm=25000 --set drivetrain.model=fixed_speed
    python run.py other_config.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sizer.config import get_path, load_config, parse_cli_value
from sizer.pipeline import CaseResult, run_case


def print_case(case: CaseResult) -> None:
    s = case.summary()
    width = max(len(k) for k in s)
    print("\n=== Case summary ===")
    for k, v in s.items():
        print(f"  {k:<{width}}  {v:.4g}" if isinstance(v, float) else f"  {k:<{width}}  {v}")
    if case.design.raw is not None:
        case.design.raw.print_geometry()


def main() -> None:
    ap = argparse.ArgumentParser(description="Air turbine sizer")
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--sweep", action="store_true", help="run the grid in the `sweep:` section")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config key, e.g. --set turbine.rpm=25000")
    args = ap.parse_args()

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key.strip()] = parse_cli_value(value)
    cfg = load_config(args.config, overrides)
    out_dir = Path(cfg["run"]["output_dir"]) / cfg["run"]["name"]

    if args.sweep:
        from sizer.sweep import run_sweep
        _, best = run_sweep(cfg, out_dir)
        print(f"\nSweep table -> {out_dir / 'sweep.csv'}")
        if best is None:
            print("No feasible design in sweep.")
            return
        case = best
        print("Best case:", {k: get_path(case.cfg, k) for k in cfg["sweep"]})
    else:
        case = run_case(cfg)

    print_case(case)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(case.summary(), indent=2, default=float))
    if cfg["run"].get("make_plots", True):
        from sizer.plotting import plot_case
        plot_case(case, out_dir / "case.png")
        print(f"Plots -> {out_dir / 'case.png'}")


if __name__ == "__main__":
    main()
