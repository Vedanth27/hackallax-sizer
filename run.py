"""CLI entry point.

    python run.py                          # single case from config.yaml
    python run.py --search                 # optimise over the ranges in search.yaml
    python run.py --search my_ranges.yaml  # ...or another ranges file
    python run.py --set turbine.rpm=25000 --set drivetrain.model=fixed_speed
    python run.py other_config.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

from sizer.config import get_path, load_config, parse_cli_value
from sizer.pipeline import CaseResult


def report_case(case: CaseResult, out_dir: Path) -> str:
    """Save (and return) the full performance report (performance.txt / performance.json)."""
    from sizer.report import format_report, performance_report
    rep = performance_report(case)
    text = format_report(rep)
    if case.drivetrain is not None:
        e = case.drivetrain
        text += (f"\n\n--- drivetrain ({case.cfg['drivetrain']['model']}) ---\n"
                 f"  electrical energy {e.energy_j / 1e3:.3f} kJ, avg {e.average_power_w:.1f} W, "
                 f"peak 1 s {e.peak_1s_power_w:.1f} W")
        if e.extra.get("report"):
            text += "\n" + e.extra["report"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "performance.txt").write_text(text, encoding="utf-8")
    (out_dir / "performance.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    return text


def check_environment() -> None:
    """Fail early (with the fix) if run outside the project venv."""
    missing = []
    for mod in ("fullflow", "RocketTurbines", "thermoprop", "CoolProp", "tqdm"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise SystemExit(
            f"Missing packages {missing} for {sys.executable}.\n"
            "You are probably not using the project venv. Either activate it:\n"
            "    Git Bash:    source .venv/Scripts/activate\n"
            "    PowerShell:  .venv\\Scripts\\Activate.ps1\n"
            "or call it directly:  .venv/Scripts/python run.py ...")


def main() -> None:
    check_environment()
    ap = argparse.ArgumentParser(description="Air turbine sizer")
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--search", nargs="?", const="search.yaml", default=None, metavar="RANGES_YAML",
                    help="optimise the design over the ranges in RANGES_YAML (default search.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config key, e.g. --set turbine.rpm=25000")
    args = ap.parse_args()

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key.strip()] = parse_cli_value(value)
    cfg = load_config(args.config, overrides)
    out_dir = Path(cfg["run"]["output_dir"]) / cfg["run"]["name"]

    t0 = time.time()
    if args.search:
        from sizer.search import run_search
        import yaml
        with open(args.search, encoding="utf-8") as fh:
            search_cfg = yaml.safe_load(fh)
        _, best = run_search(cfg, search_cfg, out_dir)
        print(f"Every evaluated design (best first) -> {out_dir / 'search.csv'}")
        if best is None:
            print("\nNo design met every limit, so there is no best design. Widen the search.yaml "
                  "ranges or relax turbine.limits, then search again.")
            return
        case = best
        print("\n=== Best design (meets every limit) ===")
        for k in search_cfg["parameters"]:
            print(f"  {k:<40} {get_path(case.cfg, k)}")
        print(f"Full config of best design -> {out_dir / 'best_config.yaml'}"
              f"  (re-run: python run.py {out_dir / 'best_config.yaml'})")
    else:
        from sizer.pipeline import get_fluids, run_case_with_trace
        with tqdm(total=2, desc="case", unit="step", leave=False) as bar:
            bar.set_postfix_str("blowdown (cached after first run)")
            trace = get_fluids(cfg, progress=True)
            bar.update()
            bar.set_postfix_str("turbine design + map")
            case = run_case_with_trace(cfg, trace)
            bar.update()
    t_case = time.time() - t0

    make_plots = cfg["run"].get("make_plots", True)
    files = []
    with tqdm(total=4 if make_plots else 2, desc="outputs", unit="step", leave=False) as bar:
        text = report_case(case, out_dir)
        (out_dir / "summary.json").write_text(json.dumps(case.summary(), indent=2, default=float))
        bar.update()
        from sizer.turbine.map import export_map
        files += export_map(case.map, case.design_info(), out_dir)
        bar.update()
        if make_plots:
            from sizer.plotting import plot_case
            plot_case(case, out_dir / "case.png")
            files.append(out_dir / "case.png")
            bar.update()
            if case.design.raw is not None:
                from sizer.turbine.blading import plot_blading
                plot_blading(case.design, out_dir / "blades.png")
                files.append(out_dir / "blades.png")
                from sizer.turbine.blading import export_cad
                files += export_cad(case.design, out_dir)
            bar.update()
    print("\n" + text)
    print(f"\nOutputs in {out_dir}: performance.txt/.json, summary.json, " + ", ".join(Path(f).name for f in files))
    print(f"Case computed in {t_case:.1f} s, total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
