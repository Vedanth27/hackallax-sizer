"""Fit the combined supply-line CdA from tank blowdown test data.

    python fit_cda.py                    # uses test_data.blowdown in config.yaml
    python fit_cda.py --set test_data.blowdown.csv=data/run2.csv
    python fit_cda.py --write            # also writes the fitted CdA into config.yaml

Outputs results/cda_fit/cda_fit.png and summary.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sizer.config import PSI, load_config, parse_cli_value
from sizer.fluids.test_fit import fit_cda, validate_with_fullflow


def plot(fit, val, path: Path, p_amb: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    g = lambda p: (np.asarray(p) - p_amb) / PSI  # noqa: E731
    a = ax[0]
    a.plot(fit.data.raw_time, g(fit.data.raw_pressure), ".", ms=2, color="0.6", label="test data (raw)")
    a.plot(fit.model_time, g(fit.model_pressure), lw=2, label=f"fit: CdA={fit.cda_mm2:.2f} mm², hA={fit.hA:.0f} W/K")
    a.plot(val["fullflow_cda"].time, g(val["fullflow_cda"].tank_pressure), "--", label="FullFlow, cda model")
    a.plot(val["fullflow_hose"].time, g(val["fullflow_hose"].tank_pressure), ":", lw=2,
           label=f"FullFlow, hose model (CdA≈{val['hose_equivalent_cda_m2'] * 1e6:.2f} mm²)")
    a.set(xlabel="time since valve open [s]", ylabel="tank pressure [psig]", title="Tank blowdown",
          xlim=(min(-1, fit.data.raw_time.min()), fit.data.time[-1] * 1.1))
    a.legend(fontsize=8)

    a = ax[1]
    a.plot(fit.data.time, g(fit.model_pressure) - g(fit.data.pressure))
    a.axhline(0, color="k", lw=0.5)
    a.set(xlabel="time [s]", ylabel="model − data [psi]", title=f"Fit residual (RMS {fit.rms_error_pa / PSI:.2f} psi)")

    a = ax[2]
    a.plot(fit.model_time, fit.model_temperature, label="fit model gas T")
    a.plot(val["fullflow_cda"].time, val["fullflow_cda"].tank_temperature, "--", label="FullFlow cda gas T")
    est = fit.extras.get("final_temperature_estimate_k")
    if est:
        a.axhline(est, color="r", ls=":", label="touch estimate (wall)")
    a.set(xlabel="time [s]", ylabel="temperature [K]", title="Tank gas temperature")
    a.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def write_cda_to_config(config_path: str, cda_mm2: float) -> None:
    text = Path(config_path).read_text(encoding="utf-8")
    new, n = re.subn(r"(\n\s+cda_mm2:\s*)([^\s#]+)", lambda m: f"{m.group(1)}{cda_mm2:.3f}", text, count=1)
    if n != 1:
        raise RuntimeError("could not find fluids.supply_line.cda.cda_mm2 in config")
    Path(config_path).write_text(new, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--write", action="store_true", help="write fitted CdA into config.yaml")
    args = ap.parse_args()
    overrides = {k.strip(): parse_cli_value(v) for k, _, v in (s.partition("=") for s in args.set)}
    cfg = load_config(args.config, overrides)
    p_amb = float(cfg["ambient"]["pressure_pa"])

    fit = fit_cda(cfg)
    val = validate_with_fullflow(cfg, fit)

    def rms(trace):
        return float(np.sqrt(np.mean((np.interp(fit.data.time, trace.time, trace.tank_pressure) - fit.data.pressure) ** 2))) / PSI

    summary = {
        "cda_mm2": fit.cda_mm2, "cda_1sigma_mm2": fit.cda_sigma_m2 * 1e6,
        "equivalent_orifice_diameter_mm": fit.equivalent_diameter_mm,
        "equivalent_cv": fit.cda_mm2 / 18.0,
        "wall_hA_w_per_k": fit.hA, "wall_hA_1sigma": fit.hA_sigma, "start_time_offset_s": fit.t_offset,
        "fit_rms_psi": fit.rms_error_pa / PSI,
        "fullflow_cda_rms_psi": rms(val["fullflow_cda"]), "fullflow_hose_rms_psi": rms(val["fullflow_hose"]),
        "hose_model_equivalent_cda_mm2": val["hose_equivalent_cda_m2"] * 1e6,
        "hose_extra_minor_K_to_match_test": val["hose_extra_K_to_match"],
        "hose_note": val["hose_note"],
        "initial_pressure_psig": (fit.tank.p0 - p_amb) / PSI, "fit_duration_s": float(fit.data.time[-1]),
        "model_final_gas_T_k": float(fit.model_temperature[-1]),
        "final_temperature_estimate_k": fit.extras.get("final_temperature_estimate_k"),
    }
    print("\n=== Supply-line CdA fit ===")
    for k, v in summary.items():
        print(f"  {k:<36} {v:.4g}" if isinstance(v, float) else f"  {k:<36} {v}")

    out = Path(cfg["run"]["output_dir"]) / "cda_fit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    plot(fit, val, out / "cda_fit.png", p_amb)
    print(f"\nPlot -> {out / 'cda_fit.png'}")
    if args.write:
        write_cda_to_config(args.config, fit.cda_mm2)
        print(f"Wrote cda_mm2 = {fit.cda_mm2:.3f} into {args.config}")


if __name__ == "__main__":
    main()
