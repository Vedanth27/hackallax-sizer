"""Graphical front end for the sizer: change an input, see the result straight away.

    python gui.py                 opens http://localhost:8765 in your browser
    python gui.py --port 9000     another port
    python gui.py --no-open       do not open a browser

Only the Python standard library is used for the server. It listens on this
machine only (127.0.0.1). The page is gui/index.html.
"""
import json
import math
import os
import sys
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from gensizer import config as C  # noqa: E402
from gensizer.generator import BY_KEY  # noqa: E402
from gensizer.match import operating_point, referred_torque, turbine_curves  # noqa: E402
from gensizer.optimize import evaluate  # noqa: E402
from gensizer.sim import simulate  # noqa: E402
from gensizer.sizer import _build, optimize, size  # noqa: E402
from gensizer.turbine import RPM  # noqa: E402

INPUTS = os.path.join(HERE, "inputs")
# Turbine-sizer inputs shown in the form when the turbine comes from the turbine sizer.
TURBINE_FIELDS = ("turbine.rpm", "turbine.mean_diameter_mm", "turbine.blade_height_over_diameter",
                  "turbine.admission_fraction", "fluids.nozzles.total_throat_area_mm2",
                  "turbine.rotor_inertia_kg_m2")
PAGE = os.path.join(HERE, "gui", "index.html")


def _num(a, digits=5):
    """numpy -> plain lists of rounded floats (JSON has no NaN or inf)."""
    a = np.asarray(a, float)
    out = [None if not math.isfinite(v) else float(f"{v:.{digits}g}") for v in a.ravel()]
    return out[0] if a.ndim == 0 else out


def _turbine_sizer_values(turbine):
    """The turbine sizer's own values for TURBINE_FIELDS, read from its input file."""
    with open(os.path.join(INPUTS, turbine["config"]), encoding="utf-8") as fh:
        base = yaml.safe_load(fh)
    return {k: C.get(base, k) for k in TURBINE_FIELDS}


def _clean(raw):
    """The design part of what the page sends (it also sends `cases`). Turbine-sizer inputs
    left at their own file's values are dropped, so they keep following that file."""
    cfg = {k: v for k, v in raw.items() if k in C.SECTIONS and k != "optimize"}
    turbine = cfg.get("turbine") or {}
    if turbine.get("source") == "turbine_sizer" and turbine.get("config"):
        same = _turbine_sizer_values(turbine)
        cfg["turbine"] = {k: v for k, v in turbine.items() if k not in same or v != same[k]}
    return cfg


def run(raw):
    """One design point: numbers for the tiles and series for the charts."""
    cfg = C.normalize(_clean(raw), INPUTS, raw.get("name", "untitled"))
    turbine, note, gen, dtr, limits = _build(cfg)
    R, N = float(cfg["load"]["resistance_ohm"]), float(cfg["gearbox"]["ratio"])
    dur = float(cfg["run"]["duration_s"])
    design, res = evaluate(turbine, gen, R, N, dtr, limits, traces=True, dt=0.01, duration=dur)
    quasi, _ = evaluate(turbine, gen, R, N, dtr, limits, dt=0.02, duration=dur, inertia_scale=0.0)
    open_res = simulate(turbine, gen, 1e9, N, dtr, dt=0.02, duration=dur)

    tr, k = res.traces, slice(None, None, 10)  # 10 Hz
    times = [t for t in cfg["run"]["curve_times_s"] if t <= dur]
    curves = []
    for t in times:
        c = turbine_curves(turbine, t, n=80)
        zero = np.nonzero(c["torque"] <= 0)[0]
        n = zero[0] + 1 if zero.size else c["omega"].size
        op = operating_point(turbine, t, gen, R, N, dtr.eta)
        curves.append({"t": t, "rpm": _num(c["omega"][:n] / RPM), "torque": _num(c["torque"][:n]),
                       "power": _num(c["power"][:n]),
                       "op": {"rpm": _num(op["rpm_turbine"]), "torque": _num(op["torque_turbine"]),
                              "power": _num(op["p_turbine"]),
                              "pct_peak": _num(100 * op["turbine_power_fraction"], 3)}})
    w = np.linspace(0, 1.05 * turbine.free_speed, 60)
    gc = gen.curves(R, n=80)
    return {
        "design": {"generator": gen.name, "resistance_ohm": R, "gear_ratio": N},
        "result": {"energy_J": design.energy, "peak_1s_W": design.peak_1s,
                   "energy_no_inertia_J": quasi.energy, "ke_left_J": design.ke_end,
                   "v_peak": design.v_peak, "i_peak": design.i_peak,
                   "torque_peak": design.t_coupling_peak, "rpm_gen_peak": design.rpm_gen_peak,
                   "rpm_turb_peak": design.rpm_turb_peak,
                   "open_load_V": float(open_res.emf_peak),
                   "open_load_turbine_rpm": float(open_res.rpm_turb_peak)},
        "limits": {"ok": design.feasible, "violated": design.violated,
                   "v": gen.v_rated * limits.v_margin,
                   "i": min(limits.fuse, gen.i_cont * limits.i_overload),
                   "torque": limits.t_coupling,
                   "turbine_rpm": None if math.isinf(turbine.omega_max) else turbine.omega_max / RPM},
        "series": {"t": _num(tr["t"][k]), "P": _num(tr["P_load"][k]), "V": _num(tr["V"][k]),
                   "I": _num(tr["I"][k]), "rpm_gen": _num(tr["rpm_gen"][k]),
                   "rpm_turb": _num(tr["rpm_turb"][k])},
        "turbine_curves": curves,
        "generator_line": {"rpm": _num(w / RPM), "torque": _num(referred_torque(gen, R, N, dtr.eta, w))},
        "generator_curves": {"rpm": _num(gc["rpm"]), "torque": _num(gc["torque"]),
                             "efficiency": _num(100 * gc["efficiency"], 4)},
        "split": {"Load (scored)": design.energy, "Left in rotor": design.ke_end,
                  "Gearbox": design.losses["gearbox"], "Generator friction": design.losses["no_load"],
                  "Brushes": design.losses["brush"], "Winding": design.losses["copper"]},
        "note": note + ". " + (gen.note[0].upper() + gen.note[1:] if gen.note else ""),
    }


def sweep(raw):
    """Every case (generator x resistor), each with its own best gear ratio."""
    cases = raw.get("cases") or {}
    cfg = C.normalize(_clean(raw), INPUTS, raw.get("name", "untitled"))
    objective = cases.get("objective", "energy_30s")
    cfg["optimize"] = {
        "objective": objective,
        "search": {"gearbox.ratio": [float(v) for v in cases.get("gear_range", [2, 60])]},
        "try": {"generator": cases.get("generators") or [cfg["generator"]],
                "load.resistance_ohm": [float(v) for v in cases.get("resistances") or
                                        [cfg["load"]["resistance_ohm"]]]}}
    _, rep = optimize(cfg, grid=16, refine=2, dt=0.02)
    scale = 1e-3 if objective == "energy_30s" else 1.0
    lines = [{"label": c["label"], "x": _num(c["x"]), "score": _num(c["score"] * scale),
              "feasible": [bool(v) for v in c["feasible"]]} for c in rep["lines"]]
    rows = sorted(rep["tried"], key=lambda r: (r["limits_ok"], r["energy_30s_J"] if scale < 1
                                               else r["peak_1s_W"]), reverse=True)
    return {"objective": objective, "unit": "kJ" if scale < 1 else "W", "lines": lines, "rows": rows}


def load(name):
    cfg = C.load(os.path.join(INPUTS, os.path.basename(name)))
    opt = cfg.pop("optimize", None) or {}
    cfg.pop("_dir")
    if cfg["turbine"]["source"] == "turbine_sizer":  # show its main inputs, at their current values
        for k, v in _turbine_sizer_values(cfg["turbine"]).items():
            cfg["turbine"].setdefault(k, v)
    tries = opt.get("try") or {}
    cfg["cases"] = {
        "objective": opt.get("objective", cfg["run"]["objective"]),
        "generators": tries.get("generator", ["1hp", "2hp"]),
        "resistances": tries.get("load.resistance_ohm", [1, 10]),
        "gear_range": (opt.get("search") or {}).get("gearbox.ratio", [2, 60])}
    return cfg


def save(raw):
    name = os.path.basename(str(raw.get("name") or "untitled")).replace(" ", "_")
    path = os.path.join(INPUTS, name + ".yaml")
    body = {"name": name, **{k: v for k, v in _clean(raw).items() if k != "name"}}
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Saved from the sizer GUI.   python size.py inputs/%s.yaml\n" % name)
        yaml.safe_dump(body, fh, sort_keys=False, allow_unicode=True)
    return {"file": name + ".yaml"}


def export(raw):
    """Full report for the design on screen: summary, 10 Hz series, curve tables and PNG figures."""
    name = os.path.basename(str(raw.get("name") or "untitled")).replace(" ", "_")
    summary = size(C.normalize(_clean(raw), INPUTS, name))
    return {"folder": os.path.relpath(summary["out_dir"], HERE)}


def listing():
    return {"files": sorted(f for f in os.listdir(INPUTS) if f.endswith((".yaml", ".yml"))),
            "generators": {k: {"name": g.name, "short": g.short or g.name, "v_rated": g.v_rated,
                                "i_cont": g.i_cont}
                           for k, g in BY_KEY.items()}}


POST = {"/api/run": run, "/api/sweep": sweep, "/api/save": save, "/api/export": export}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _guard(self, fn, *args):
        try:
            self._send(200, fn(*args))
        except Exception as err:  # show the reason on the page instead of a dead request
            traceback.print_exc()
            self._send(400, {"error": f"{type(err).__name__}: {err}"})

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            with open(PAGE, "rb") as fh:
                self._send(200, fh.read(), "text/html; charset=utf-8")
        elif url.path == "/api/inputs":
            self._guard(listing)
        elif url.path == "/api/load":
            self._guard(load, parse_qs(url.query).get("file", [""])[0])
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        fn = POST.get(urlparse(self.path).path)
        if not fn:
            return self._send(404, {"error": "not found"})
        raw = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        self._guard(fn, raw)

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8765
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"sizer GUI at {url}   (Ctrl+C to stop)")
    if "--no-open" not in argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main(sys.argv[1:])
