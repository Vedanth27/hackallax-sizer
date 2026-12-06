"""The overall sizer: one input file in, one results folder out.

    1. turbine curves      torque and power vs speed through the run
    2. generator curves    torque and efficiency vs speed for the load R
    3. combine             the two torque curves cross at the running point,
                           for the given gear ratio and R
    4. simulate            30 s run with inertia: energy, peak power, limit checks
    (optimize)             if the input has an `optimize` block, first sweep the
                           listed parameters within their bounds for the best objective

From Python:   from gensizer.sizer import size;  summary = size("inputs/baseline.yaml")
"""
import copy
import csv
import itertools
import json
import os

import numpy as np

from . import config as C
from .match import match, operating_point, turbine_curves
from .optimize import _feasible, _search, evaluate, startup_torque
from .sim import simulate
from .turbine import RPM

SEARCHABLE = ("load.resistance_ohm", "gearbox.ratio")  # the continuous knobs


def _build(cfg):
    turbine, note = C.build_turbine(cfg)
    return turbine, note, C.build_generator(cfg), C.build_drivetrain(cfg), C.build_limits(cfg)


def optimize(cfg, grid=20, refine=2, map_points=30, dt=0.01):
    """Sweep the parameters in cfg["optimize"] and return (best cfg, report dict).

    optimize.search  continuous ranges [low, high] for load.resistance_ohm and/or gearbox.ratio
    optimize.try     any other parameter: a list of values, every combination is tried
    optimize.objective  energy_30s or peak_1s (defaults to run.objective)
    """
    opt = cfg["optimize"]
    objective = opt.get("objective", cfg["run"]["objective"])
    field = C.OBJECTIVES[objective]
    search = opt.get("search") or {}
    tries = opt.get("try") or {}
    bad = set(search) - set(SEARCHABLE)
    if bad:
        raise ValueError(f"optimize.search only takes {SEARCHABLE}; put {sorted(bad)} under optimize.try")
    sim_kw = dict(dt=dt, duration=cfg["run"]["duration_s"])

    def ranges(c):
        return [tuple(search.get(k, [C.get(c, k)] * 2)) for k in SEARCHABLE]

    rows, best, lines = [], None, []
    keys = list(tries)
    for combo in itertools.product(*(tries[k] for k in keys)):
        c = copy.deepcopy(cfg)
        for k, v in zip(keys, combo):
            C.put(c, k, v)
        turbine, _, gen, dtr, limits = _build(c)
        r_range, n_range = ranges(c)
        line = None
        if len(search) == 1:
            # One knob searched: scan the whole range first. The feasible part can be in
            # separate pieces (a rating broken in the middle), so the scan picks the piece
            # and the fine search then works between the scan points either side of the best.
            key = next(iter(search))
            x = np.geomspace(*search[key], 80)
            res = simulate(turbine, gen, x if key == SEARCHABLE[0] else r_range[0],
                           x if key == SEARCHABLE[1] else n_range[0], dtr, **sim_kw)
            ok = _feasible(res, gen, turbine, limits)
            val = getattr(res, field)
            line = {"label": _combo_label(keys, combo), "x": x, "score": val, "energy": res.energy,
                    "peak_1s": res.peak_1s, "feasible": ok}
            k = int(np.argmax(np.where(ok, val, -np.inf) if ok.any() else val))
            near = (float(x[max(k - 1, 0)]), float(x[min(k + 1, x.size - 1)]))
            if key == SEARCHABLE[0]:
                r_range = near
            else:
                n_range = near
        r, n = _search(turbine, gen, dtr, limits, r_range, n_range, grid, refine, sim_kw, field)
        d, _ = evaluate(turbine, gen, r, n, dtr, limits, **sim_kw)
        C.put(c, "load.resistance_ohm", r)
        C.put(c, "gearbox.ratio", n)
        rows.append({**dict(zip(keys, combo)), "resistance_ohm": r, "gear_ratio": n,
                     "energy_30s_J": d.energy, "peak_1s_W": d.peak_1s, "limits_ok": d.feasible,
                     "violated": d.violated, "peak_voltage_V": d.v_peak, "peak_current_A": d.i_peak,
                     "peak_coupling_torque_Nm": d.t_coupling_peak,
                     "startup_torque_worst_case_Nm": _startup_worst_case(turbine, gen, r, n, dtr, d),
                     "peak_generator_rpm": d.rpm_gen_peak})
        rank = (d.feasible, d.energy if field == "energy" else d.peak_1s)
        if best is None or rank > best[0]:
            best = (rank, c)
        if line:
            lines.append({**line, "rank": rank})
    best_cfg = best[1]
    lines.sort(key=lambda c: c["rank"], reverse=True)

    report = {"objective": objective, "search": {k: list(v) for k, v in search.items()},
              "tried": rows, "tried_keys": keys, "map": None, "lines": lines,
              "line_key": next(iter(search)) if len(search) == 1 else None}
    if len(search) == 2:  # dense map over (R, N) at the winning combination, for the plot
        turbine, _, gen, dtr, limits = _build(best_cfg)
        r_ax = np.geomspace(*search["load.resistance_ohm"], map_points)
        n_ax = np.geomspace(*search["gearbox.ratio"], map_points)
        res = simulate(turbine, gen, r_ax[:, None], n_ax[None, :], dtr, **sim_kw)
        report["map"] = {"R": r_ax, "N": n_ax, "score": getattr(res, field),
                         "energy": res.energy, "peak_1s": res.peak_1s,
                         "feasible": _feasible(res, gen, turbine, limits)}
    return best_cfg, report


def _startup_worst_case(turbine, gen, R, N, dtr, design):
    """Peak torque at the generator input if the turbine rotor had no inertia, so the
    whole stall torque lands on the generator rotor at once. The real rotor's inertia
    only lowers this, so it is the number to hold against the structural limit."""
    return max(startup_torque(turbine, gen, R, N, dtr), design.t_coupling_peak)


def _combo_label(keys, combo):
    """Short name of one tried combination, e.g. 'Baldor 1 hp, 10 Ω'."""
    parts = []
    for k, v in zip(keys, combo):
        if k == "generator":
            parts.append(C.BY_KEY[v].short or C.BY_KEY[v].name)
        elif k == "load.resistance_ohm":
            parts.append(f"{v:g} Ω")
        else:
            parts.append(f"{k.split('.')[-1]} {v}")
    return ", ".join(parts) or "as given"


def size(cfg, out_dir=None, plots=True, write=True):
    """Run the sizer for an input file (path) or an already-loaded config. Returns the summary."""
    if isinstance(cfg, str):
        cfg = C.load(cfg)
    opt_report = None
    if cfg.get("optimize"):
        cfg, opt_report = optimize(cfg)

    turbine, note, gen, dtr, limits = _build(cfg)
    R, N = float(cfg["load"]["resistance_ohm"]), float(cfg["gearbox"]["ratio"])
    duration = cfg["run"]["duration_s"]
    times = [t for t in cfg["run"]["curve_times_s"] if t <= duration]

    # 4. the scored run, with inertia; and the same design with inertia switched off
    design, res = evaluate(turbine, gen, R, N, dtr, limits, traces=True, dt=0.005, duration=duration)
    no_inertia, _ = evaluate(turbine, gen, R, N, dtr, limits, dt=0.01, duration=duration,
                             inertia_scale=0.0)
    # 3. where the two torque curves cross through the run
    points = [{"t_s": t, **operating_point(turbine, t, gen, R, N, dtr.eta)} for t in times]
    # design rule for comparison: match the halves at one third of the run
    t_match = duration / 3
    try:
        rule = match(turbine, t_match, gen, dtr.eta)
        rule = {"t_s": t_match, "gear_ratio": rule["N"], "resistance_ohm": rule["R"]}
    except ValueError:
        rule = None
    # fault case: load goes open circuit, nothing brakes the rotor but friction
    open_res = simulate(turbine, gen, 1e9, N, dtr, dt=0.01, duration=duration)
    robust = {}
    for s in cfg["run"]["robustness_torque_scales"]:
        d, _ = evaluate(turbine.scaled(torque=s), gen, R, N, dtr, limits, dt=0.01, duration=duration)
        robust[f"{s:g}"] = {"energy_30s_J": d.energy, "peak_1s_W": d.peak_1s, "limits_ok": d.feasible}

    split = {"Load (scored)": design.energy, "Left in rotor": design.ke_end,
             "Gearbox": design.losses["gearbox"], "Generator friction": design.losses["no_load"],
             "Brushes": design.losses["brush"], "Winding": design.losses["copper"]}
    summary = {
        "name": cfg["name"],
        "objective": cfg["run"]["objective"],
        "design": {"generator": gen.name, "resistance_ohm": R, "gear_ratio": N,
                   "chosen_by": "optimizer" if opt_report else "input file"},
        "result": {"energy_30s_J": design.energy, "peak_1s_W": design.peak_1s,
                   "energy_30s_no_inertia_J": no_inertia.energy,
                   "peak_voltage_V": design.v_peak, "peak_current_A": design.i_peak,
                   "peak_coupling_torque_Nm": design.t_coupling_peak,
                   "startup_torque_worst_case_Nm": _startup_worst_case(turbine, gen, R, N, dtr, design),
                   "peak_generator_rpm": design.rpm_gen_peak,
                   "peak_turbine_rpm": design.rpm_turb_peak,
                   "kinetic_energy_left_J": design.ke_end,
                   "turbine_shaft_work_J": design.losses["turbine_work"]},
        "limits": {"ok": design.feasible, "violated": design.violated},
        "energy_split_J": split,
        "operating_points": [
            {"t_s": p["t_s"], "turbine_rpm": p["rpm_turbine"], "generator_rpm": p["rpm_gen"],
             "turbine_power_W": p["p_turbine"],
             "pct_of_turbine_peak_power": 100 * p["turbine_power_fraction"],
             "load_W": p["p_load"], "generator_efficiency_pct": 100 * p["efficiency_gen"]}
            for p in points],
        "curve_match_rule": rule,
        "open_load_fault": {
            "peak_voltage_V": float(open_res.emf_peak), "rated_voltage_V": gen.v_rated,
            "exceeds_voltage_rating": bool(open_res.emf_peak > gen.v_rated),
            "peak_turbine_rpm": float(open_res.rpm_turb_peak),
            "turbine_max_rpm": None if np.isinf(turbine.omega_max) else turbine.omega_max / RPM,
            "exceeds_turbine_max_rpm": bool(open_res.rpm_turb_peak * RPM > turbine.omega_max)},
        "robustness_turbine_torque": robust,
        "optimizer": None if not opt_report else {
            "objective": opt_report["objective"], "search": opt_report["search"],
            "tried_keys": opt_report["tried_keys"], "tried": opt_report["tried"]},
        "assumptions": [note, f"gearbox efficiency {dtr.eta:g}",
                        gen.note or f"{gen.name}: constants from the catalog"],
    }
    if not write:
        return summary

    out_dir = out_dir or os.path.join(os.path.dirname(cfg["_dir"]), "runs", cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    _write_timeseries(res.traces, duration, os.path.join(out_dir, "timeseries.csv"))
    _write_turbine_curves(turbine, times, os.path.join(out_dir, "turbine_curves.csv"))
    _write_generator_curves(gen, R, os.path.join(out_dir, "generator_curves.csv"))
    if opt_report and opt_report["map"]:
        _write_map(opt_report["map"], os.path.join(out_dir, "sweep.csv"))
    if opt_report and opt_report["lines"]:
        _write_lines(opt_report, os.path.join(out_dir, "sweep.csv"))

    if plots:
        from . import plots as P
        f = lambda name: os.path.join(out_dir, name)
        P.plot_turbine_curves(turbine, times, f("1_turbine_curves.png"), note=note)
        P.plot_generator_curves(gen, [R], f("2_generator_curves.png"))
        P.plot_matching(turbine, gen, R, N, dtr.eta, times, f("3_matching.png"), note=note)
        P.plot_timeseries(res.traces, gen, limits, f("4_timeseries.png"), note=note)
        P.plot_losses(split, f("5_energy_split.png"), note=note)
        if opt_report and opt_report["map"]:
            m = opt_report["map"]
            kj = opt_report["objective"] == "energy_30s"
            best = design.energy / 1e3 if kj else design.peak_1s
            P.plot_sweep_map(m["R"], m["N"], m["score"] / 1e3 if kj else m["score"], m["feasible"],
                             (R, N, best), f("6_sweep_map.png"),
                             score_label="30 s energy, kJ" if kj else "best 1 s power, W", note=note)
        if opt_report and opt_report["lines"]:
            kj = opt_report["objective"] == "energy_30s"
            cases = [{**c, "score": c["score"] / 1e3 if kj else c["score"]} for c in opt_report["lines"]]
            P.plot_sweep_lines(
                cases, f("6_sweep.png"), note=note,
                x_label=("gear ratio, turbine rpm / generator rpm"
                         if opt_report["line_key"] == "gearbox.ratio" else "load resistance, Ω"),
                score_label="30 s energy, kJ" if kj else "best 1 s power, W")
    summary["out_dir"] = out_dir
    return summary


def _write_timeseries(tr, duration, path):
    """Resample the run to 10 Hz."""
    t = np.arange(0, duration + 1e-9, 0.1)
    cols = [("generator_rpm", "rpm_gen"), ("turbine_rpm", "rpm_turb"), ("load_V", "V"),
            ("current_A", "I"), ("load_W", "P_load"), ("coupling_torque_Nm", "T_coupling"),
            ("turbine_torque_Nm", "T_turbine")]
    data = [np.interp(t, tr["t"], tr[key]) for _, key in cols]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s"] + [name for name, _ in cols])
        for i, ti in enumerate(t):
            w.writerow([f"{ti:.1f}"] + [f"{d[i]:.5g}" for d in data])


def _write_turbine_curves(turbine, times, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "turbine_rpm", "torque_Nm", "power_W"])
        for t in times:
            c = turbine_curves(turbine, t, n=60)
            for om, tq, p in zip(c["omega"], c["torque"], c["power"]):
                w.writerow([f"{t:g}", f"{om / RPM:.5g}", f"{tq:.5g}", f"{p:.5g}"])


def _write_generator_curves(gen, R, path):
    c = gen.curves(R, n=100)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["generator_rpm", "torque_Nm", "efficiency_pct", "load_V", "current_A", "load_W"])
        for i in range(len(c["rpm"])):
            w.writerow([f"{c['rpm'][i]:.5g}", f"{c['torque'][i]:.5g}", f"{100 * c['efficiency'][i]:.4g}",
                        f"{c['V'][i]:.5g}", f"{c['I'][i]:.5g}", f"{c['p_load'][i]:.5g}"])


def _write_map(m, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["resistance_ohm", "gear_ratio", "energy_30s_J", "peak_1s_W", "within_limits"])
        for i, r in enumerate(m["R"]):
            for j, n in enumerate(m["N"]):
                w.writerow([f"{r:.4g}", f"{n:.4g}", f"{m['energy'][i, j]:.5g}",
                            f"{m['peak_1s'][i, j]:.5g}", int(m["feasible"][i, j])])


def _write_lines(opt_report, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", opt_report["line_key"], "energy_30s_J", "peak_1s_W", "within_limits"])
        for c in opt_report["lines"]:
            for i, x in enumerate(c["x"]):
                w.writerow([c["label"], f"{x:.4g}", f"{c['energy'][i]:.5g}", f"{c['peak_1s'][i]:.5g}",
                            int(c["feasible"][i])])


def report(summary):
    """Short plain-text report of a summary."""
    d, r = summary["design"], summary["result"]
    lines = [
        f"{summary['name']}: {d['generator']}, {d['resistance_ohm']:.1f} ohm, gear {d['gear_ratio']:.2f}:1 "
        f"(chosen by {d['chosen_by']})",
        f"  30 s energy   {r['energy_30s_J'] / 1e3:.2f} kJ   (curves alone, no inertia: "
        f"{r['energy_30s_no_inertia_J'] / 1e3:.2f} kJ)",
        f"  best 1 s      {r['peak_1s_W']:.0f} W",
        f"  peaks         {r['peak_voltage_V']:.0f} V, {r['peak_current_A']:.1f} A, "
        f"{r['peak_coupling_torque_Nm']:.1f} N m, generator {r['peak_generator_rpm']:.0f} rpm, "
        f"turbine {r['peak_turbine_rpm']:.0f} rpm",
        f"  start-up      {r['startup_torque_worst_case_Nm']:.1f} N m at the generator input, worst case "
        f"(turbine rotor with no inertia)",
        f"  limits        {'ok' if summary['limits']['ok'] else 'BROKEN: ' + ', '.join(summary['limits']['violated'])}",
    ]
    o = summary["open_load_fault"]
    lines.append(f"  open load     {o['peak_voltage_V']:.1f} V against a {o['rated_voltage_V']:.0f} V rating"
                 f"{'  <-- EXCEEDS RATING' if o['exceeds_voltage_rating'] else ''}")
    if o.get("turbine_max_rpm"):
        lines.append(f"                turbine reaches {o['peak_turbine_rpm']:.0f} rpm against its "
                     f"{o['turbine_max_rpm']:.0f} rpm limit"
                     f"{'  <-- ROTOR OVERSPEED' if o['exceeds_turbine_max_rpm'] else ''}")
    for s, v in summary["robustness_turbine_torque"].items():
        lines.append(f"  turbine torque x{s}: {v['energy_30s_J'] / 1e3:.2f} kJ, "
                     f"limits {'ok' if v['limits_ok'] else 'BROKEN'}")
    if summary["optimizer"]:
        lines.append(f"  optimizer ({summary['optimizer']['objective']}), each combination tried:")
        tried_keys = summary["optimizer"]["tried_keys"]
        for row in summary["optimizer"]["tried"]:
            extra = ", ".join(f"{k} = {v}" for k, v in row.items() if k in tried_keys)
            lines.append(f"    {extra or 'as given':44s} -> {row['resistance_ohm']:4.1f} ohm, "
                         f"gear {row['gear_ratio']:5.2f}, {row['energy_30s_J'] / 1e3:.2f} kJ, "
                         f"{row['peak_1s_W']:.0f} W, {row['peak_voltage_V']:.0f} V, "
                         f"{row['peak_current_A']:.1f} A, start-up {row['startup_torque_worst_case_Nm']:.1f} N m"
                         f"{'' if row['limits_ok'] else '  (breaks limits)'}")
    for a in summary["assumptions"]:
        lines.append(f"  assumed: {a}")
    return "\n".join(lines)
