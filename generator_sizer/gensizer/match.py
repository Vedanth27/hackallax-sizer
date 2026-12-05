"""Unify the two halves through the gear ratio.

Each half is solved on its own:
    turbine    torque vs speed -> power vs speed -> the speed of peak power
    generator  for that shaft power, the speed (and load R) of best efficiency
Then    gear ratio N = turbine peak-power speed / generator best speed.

operating_point() is the other direction: for a chosen R and N, where the
turbine torque curve and the generator torque curve (referred through the
gearbox) cross. That crossing is the steady running point; the time simulation
(sim.py) adds how long the rotor takes to get there.
"""
import numpy as np

from .turbine import RPM


def turbine_curves(turbine, t, n=400):
    """Turbine half at time t: torque and power vs speed, and the peak-power point."""
    omega = np.linspace(0.0, 1.05 * turbine.free_speed, n)
    torque = np.maximum(turbine.torque(t, omega)[0], 0.0)
    power = torque * omega
    k = int(np.argmax(power))
    return {"omega": omega, "torque": torque, "power": power,
            "omega_peak": float(omega[k]), "p_peak": float(power[k])}


def referred_torque(gen, R, N, eta, omega_turbine):
    """Generator braking torque as the turbine shaft feels it through the gearbox."""
    return gen.torque(np.asarray(omega_turbine, float) / N, R) / (N * eta)


def operating_point(turbine, t, gen, R, N, eta=0.92):
    """Steady running point at time t: where the two torque curves cross."""
    f = lambda w: turbine.torque(t, np.array([w]))[0][0] - float(referred_torque(gen, R, N, eta, w))
    lo, hi = 0.0, 1.05 * turbine.free_speed
    if f(lo) <= 0:
        w = 0.0  # turbine cannot break the generator away
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        w = 0.5 * (lo + hi)
    tq = float(turbine.torque(t, np.array([w]))[0][0])
    p_turb = tq * w
    el = {k: float(v) for k, v in gen.electrical(w / N, R).items()}
    peak = turbine_curves(turbine, t)["p_peak"]
    return {"rpm_turbine": w / RPM, "rpm_gen": w / N / RPM, "torque_turbine": tq,
            "torque_gen": float(gen.torque(w / N, R)), "p_turbine": p_turb,
            "turbine_power_fraction": p_turb / peak if peak > 0 else 0.0,
            "p_load": el["p_load"], "V": el["V"], "I": el["I"],
            "efficiency_gen": el["efficiency"],
            "efficiency_shaft_to_load": el["p_load"] / p_turb if p_turb > 0 else 0.0}


def match(turbine, t, gen, eta=0.92, i_max=None):
    """Design rule at time t: turbine at its peak-power speed, generator at its
    best-efficiency speed for that power, gear ratio joins the two speeds."""
    tc = turbine_curves(turbine, t)
    best = gen.best_speed(eta * tc["p_peak"], i_max=i_max)
    return {"N": tc["omega_peak"] / best["omega"], "R": best["R"],
            "rpm_turbine": tc["omega_peak"] / RPM, "rpm_gen": best["omega"] / RPM,
            "p_turbine": tc["p_peak"], "p_load": best["p_load"], "V": best["V"],
            "I": best["I"], "efficiency_gen": best["efficiency"]}
