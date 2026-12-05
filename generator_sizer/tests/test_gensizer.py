"""Checks for gensizer. Run:  python tests/test_gensizer.py   (also works under pytest)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gensizer import (BALDOR_2HP, RPM, Drivetrain, LinearTurbine, MapTurbine,  # noqa: E402
                      best_electrical, simulate)
from placeholder_turbine import placeholder_turbine  # noqa: E402

_TURB = None


def turb():
    global _TURB
    if _TURB is None:
        _TURB = placeholder_turbine()
    return _TURB


def test_quasisteady_limit_matches_model_py():
    """No inertia, 2 hp Baldor, 12 ohm, gear 11 (1550 rpm free speed at the generator)
    must reproduce model.py: 5.40 kJ, 282 W best 1 s, 880 rpm at start."""
    r = simulate(turb(), BALDOR_2HP, 12.0, 11.0, Drivetrain(eta=0.92), inertia_scale=0.0)
    assert abs(float(r.energy) - 5402.7) < 0.005 * 5402.7, float(r.energy)
    assert abs(float(r.peak_1s) - 281.7) < 0.01 * 281.7, float(r.peak_1s)
    assert abs(float(r.rpm_gen_peak) - 880.2) < 2.0, float(r.rpm_gen_peak)


def test_energy_balance_with_inertia():
    """Turbine work = gearbox loss + generator losses + load + kinetic energy left."""
    r = simulate(turb(), BALDOR_2HP, 12.0, 11.0, dt=0.002)
    out = r.e_gearbox + r.e_noload + r.e_brush + r.e_copper + r.energy + r.ke_end
    assert abs(float(out / r.w_turbine) - 1) < 0.01, float(out / r.w_turbine)
    assert float(r.ke_end) > 100  # inertia really is storing energy


def test_constant_turbine_steady_state():
    """Constant turbine, no inertia: load power equals the hand-solved torque balance."""
    g, eta, n, rl, ts, wf = BALDOR_2HP, 0.92, 10.0, 12.0, 1.0, 1500 * RPM * 10
    t = LinearTurbine.constant(ts, wf, J=0.0)
    r = simulate(t, g, rl, n, Drivetrain(eta=eta), duration=2.0, inertia_scale=0.0)
    # eta*n*ts*(1 - n*w/wf) = kt*(ke*w - vb)/(rw+rl) + t_nl  -> solve for w
    a = eta * n * n * ts / wf + g.kt * g.ke / (g.rw + rl)
    w = (eta * n * ts + g.kt * g.v_brush / (g.rw + rl) - g.t_nl) / a
    p = ((g.ke * w - g.v_brush) / (g.rw + rl)) ** 2 * rl
    assert abs(float(r.peak_1s) - p) < 1e-6 * p, (float(r.peak_1s), p)


def test_map_turbine_equals_linear():
    """The same turbine delivered as a table gives the same answer as the line."""
    lin = turb()
    omega = np.linspace(0, 1.3 * lin.free_speed, 14)
    tab = MapTurbine.from_callable(lambda t, w: float(lin.torque(t, np.array(w))[0]),
                                   lin.t[::20], omega, lin.J)
    a = simulate(lin, BALDOR_2HP, 12.0, 11.0, dt=0.01)
    b = simulate(tab, BALDOR_2HP, 12.0, 11.0, dt=0.01)
    assert abs(float(b.energy / a.energy) - 1) < 0.002, float(b.energy / a.energy)
    assert abs(tab.free_speed / lin.free_speed - 1) < 0.01


def test_optimizer_finds_the_known_optimum():
    """No inertia, 2 hp: best is about 10 ohm and 1540 rpm free speed (gear ~11.1),
    5.41 kJ (results.json: energy_vs_R peak 5.415 kJ at 10 ohm)."""
    rep = best_electrical(turb(), generators=[BALDOR_2HP], inertia_scale=0.0, robust_scales=())
    d = rep.best
    assert d.feasible
    assert 5405 < d.energy < 5440, d.energy
    assert 8.0 < d.R < 12.5, d.R
    assert d.r_window[0] < 10 < d.r_window[1]


def test_generator_power_adds_up():
    """Shaft power in = load + copper + brush + friction, at any speed and load."""
    from gensizer import BALDOR_1HP
    e = BALDOR_1HP.electrical(np.linspace(20, 250, 30), 8.0)
    out = e["p_load"] + e["p_copper"] + e["p_brush"] + e["p_noload"]
    assert np.allclose(out, e["p_shaft"], rtol=1e-3)
    assert (e["efficiency"] < 8.0 / (8.0 + BALDOR_1HP.rw)).all()  # ceiling R / (R + Rw)


def test_operating_point_is_the_no_inertia_simulation():
    """Crossing of the two torque curves at t = 10 s equals the simulated power there."""
    from gensizer import operating_point
    op = operating_point(turb(), 10.0, BALDOR_2HP, 12.0, 11.0)
    r = simulate(turb(), BALDOR_2HP, 12.0, 11.0, inertia_scale=0.0, traces=True, dt=0.01)
    assert abs(op["p_load"] / float(r.traces["P_load"][1000]) - 1) < 1e-4
    assert abs(op["torque_turbine"] * 11.0 * 0.92 / op["torque_gen"] - 1) < 1e-6


def test_match_is_the_best_point_at_that_instant():
    """Nothing near the matched (R, N) gives more load power at that instant."""
    from gensizer import BALDOR_1HP, match, operating_point
    m = match(turb(), 0.0, BALDOR_1HP)
    p0 = operating_point(turb(), 0.0, BALDOR_1HP, m["R"], m["N"])["p_load"]
    assert abs(p0 / m["p_load"] - 1) < 1e-3, (p0, m["p_load"])
    for fr in (0.9, 1.0, 1.1):
        for fn in (0.9, 1.0, 1.1):
            p = operating_point(turb(), 0.0, BALDOR_1HP, m["R"] * fr, m["N"] * fn)["p_load"]
            assert p <= p0 * (1 + 1e-4), (fr, fn, p, p0)


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def test_sizer_evaluates_the_input_file():
    """The baseline input gives the same energy as calling the simulation directly."""
    from gensizer import BALDOR_1HP
    from gensizer.sizer import size
    s = size(os.path.join(ROOT, "inputs", "baseline.yaml"), write=False)
    direct = float(simulate(turb(), BALDOR_1HP, 9.2, 5.62, dt=0.005).energy)
    assert abs(s["result"]["energy_30s_J"] / direct - 1) < 1e-9
    assert s["limits"]["ok"] and s["design"]["chosen_by"] == "input file"
    assert len(s["operating_points"]) == 4
    assert abs(sum(s["energy_split_J"].values()) / s["result"]["turbine_shaft_work_J"] - 1) < 0.01


def test_sizer_optimizer_respects_bounds_and_objective():
    """The sweep beats the baseline, stays inside its bounds, and the peak-power
    objective finds at least as much peak power as the energy objective does."""
    from gensizer import config as C
    from gensizer.sizer import size
    cfg = C.load(os.path.join(ROOT, "inputs", "optimize.yaml"))
    cfg["optimize"]["try"] = {"generator": ["1hp"]}
    e = size(dict(cfg), write=False)
    base = size(os.path.join(ROOT, "inputs", "baseline.yaml"), write=False)
    assert e["design"]["chosen_by"] == "optimizer"
    assert e["result"]["energy_30s_J"] >= base["result"]["energy_30s_J"]
    assert 3 <= e["design"]["gear_ratio"] <= 15 and 3 <= e["design"]["resistance_ohm"] <= 30
    cfg["optimize"]["objective"] = "peak_1s"
    p = size(dict(cfg), write=False)
    assert p["result"]["peak_1s_W"] >= e["result"]["peak_1s_W"] - 0.5
    assert p["result"]["energy_30s_J"] <= e["result"]["energy_30s_J"] + 1.0


def test_config_rejects_misspelled_sections():
    import tempfile
    from gensizer import config as C
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "bad.yaml")
        with open(path, "w") as fh:
            fh.write("gearbx:\n  ratio: 5\n")
        try:
            C.load(path)
        except ValueError as err:
            assert "gearbx" in str(err)
        else:
            raise AssertionError("misspelled section was accepted")


def test_turbine_drop_in_slot():
    """The sizer runs on a turbine supplied by a Python function, and the two ways of
    writing that function (straight line, sampled torque function) agree."""
    from gensizer import config as C
    from gensizer.sizer import size
    cfg = C.load(os.path.join(ROOT, "inputs", "dummy_turbine.yaml"))
    cfg.pop("optimize")
    a = size(dict(cfg), write=False)
    cfg["turbine"] = dict(cfg["turbine"], function="turbine_dummy:build_from_function")
    b = size(dict(cfg), write=False)
    assert a["limits"]["ok"] and a["result"]["energy_30s_J"] > 1000
    assert abs(b["result"]["energy_30s_J"] / a["result"]["energy_30s_J"] - 1) < 0.002
    assert "DUMMY" in a["assumptions"][0]


if __name__ == "__main__":
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t0:.1f} s)")
