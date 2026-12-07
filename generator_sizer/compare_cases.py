"""Compare motor and load-resistor choices on the finished turbine run, for the slides.

    ../.venv/Scripts/python compare_cases.py

Every input comes from config.yaml at the repo root (its drivetrain section) and the turbine
hand-off files in results/<run.name>. Each case runs at its own best gear ratio inside the
limits (coupling torque, current, rated voltage, turbine bearing speed).
Writes runs/comparison/: 1_energy.png, 2_energy_split.png, 3_power.png and cases.csv.
"""
import csv
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

from gensizer import RPM, Drivetrain, Limits, best_ratio, evaluate, pipeline_turbine  # noqa: E402
from gensizer import plots as P  # noqa: E402
from sizer.drivetrain.gensizer_model import build_generator  # noqa: E402

# What is compared: keys of drivetrain.generators in config.yaml, and the two resistors the rules allow.
GENERATORS = {"baldor_1hp": "1 hp Baldor", "baldor_2hp": "2 hp Baldor"}
RESISTANCES = (10.0, 1.0)
OUT = os.path.join(HERE, "runs", "comparison")


def main():
    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    dc, run = cfg["drivetrain"], cfg["run"]
    limits = Limits(t_coupling=float(dc["limits"]["coupling_torque_nm"]), fuse=float(dc["limits"]["fuse_a"]))
    gearbox = Drivetrain(eta=float(dc["gearbox_efficiency"]))
    max_rpm = dc["limits"].get("turbine_max_rpm")
    turbine = pipeline_turbine.from_results(os.path.join(REPO, run["output_dir"], run["name"]), None,
                                            float(max_rpm) * RPM if max_rpm else None)
    duration, dt = float(run["duration_s"]), 1.0 / (20 * float(run["sample_rate_hz"]))

    cases = []
    for key, name in GENERATORS.items():
        gen = build_generator(key, dc["generators"][key])
        for R in RESISTANCES:
            N = best_ratio(turbine, gen, R, gearbox, limits, tuple(float(v) for v in dc["gear_ratio_range"]),
                           dt=2 * dt, duration=duration)
            d, res = evaluate(turbine, gen, R, N, gearbox, limits, traces=True, dt=dt, duration=duration)
            L = d.losses
            cases.append({
                "label": f"{name}, {R:g} Ω", "generator": key, "R": R, "N": N, "energy": d.energy,
                "feasible": d.feasible, "peak_1s": d.peak_1s, "v_peak": d.v_peak, "i_peak": d.i_peak,
                "rpm_turb_peak": d.rpm_turb_peak, "t_coupling_peak": d.t_coupling_peak,
                "shaft_work": L["turbine_work"], "t": res.traces["t"], "p_load": res.traces["P_load"],
                "split": {"Load (scored)": d.energy,
                          "Generator winding + brushes": L["copper"] + L["brush"],
                          "Friction: generator + gearbox": L["no_load"] + L["gearbox"],
                          "Left spinning": d.ke_end}})
    cases.sort(key=lambda c: -c["energy"])  # best first: it takes the accent colour in every figure

    os.makedirs(OUT, exist_ok=True)
    P.plot_case_energy(cases, os.path.join(OUT, "1_energy.png"))
    P.plot_case_split(cases, os.path.join(OUT, "2_energy_split.png"))
    P.plot_case_power(cases, os.path.join(OUT, "3_power.png"))
    cols = ["label", "generator", "R", "N", "energy", "shaft_work", "peak_1s", "v_peak", "i_peak",
            "rpm_turb_peak", "t_coupling_peak", "feasible"]
    with open(os.path.join(OUT, "cases.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "generator", "load_ohm", "gear_ratio", "energy_30s_J", "turbine_shaft_work_J",
                    "peak_1s_W", "peak_V", "peak_A", "peak_turbine_rpm", "peak_coupling_torque_Nm",
                    "limits_ok"] + [f"{k}_J" for k in cases[0]["split"]])
        for c in cases:
            w.writerow([c[k] for k in cols] + list(c["split"].values()))
    for c in cases:
        print(f"{c['label']:18s} gear {c['N']:5.2f}:1  {c['energy'] / 1e3:5.2f} kJ  "
              f"{'ok' if c['feasible'] else 'BREAKS LIMITS'}")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
