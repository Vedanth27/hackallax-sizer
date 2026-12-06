"""Time-domain simulation of turbine -> gearbox -> generator -> load resistor.

One state per candidate, the generator shaft speed w:

    (J_gen + J_gb + J_turbine * N^2) * dw/dt = eta * N * T_turbine(t, N*w) - T_gen(w, R)

Integrated with backward Euler (Newton solve each step), so it is stable for any
inertia. With inertia_scale = 0 it becomes the quasi-steady torque balance of the
old model.py. All candidates (arrays of R and N) are advanced together.
"""
from dataclasses import dataclass

import numpy as np

from .drivetrain import Drivetrain
from .turbine import RPM


@dataclass
class SimResult:
    R: np.ndarray               # load resistance, ohm
    N: np.ndarray               # gear ratio, turbine rpm / generator rpm
    energy: np.ndarray          # scored energy into the load over the run, J
    peak_1s: np.ndarray         # best 1 s average load power, W
    ke_end: np.ndarray          # kinetic energy left in the rotors at the end, J
    t_coupling_peak: np.ndarray  # peak torque at the generator input shaft, N m
    v_peak: np.ndarray          # peak load voltage, V
    emf_peak: np.ndarray        # peak back-EMF, V
    i_peak: np.ndarray          # peak current, A
    rpm_gen_peak: np.ndarray
    rpm_gen_end: np.ndarray
    rpm_turb_peak: np.ndarray
    w_turbine: np.ndarray       # turbine shaft work, J
    e_gearbox: np.ndarray       # losses, J
    e_noload: np.ndarray
    e_brush: np.ndarray
    e_copper: np.ndarray
    traces: dict | None = None  # time series, only when traces=True


def simulate(turbine, gen, R, N, drivetrain=None, duration=30.0, dt=0.005,
             inertia_scale=1.0, traces=False, newton=6):
    """Run the 30 s test for every (R, N) pair (arrays broadcast together)."""
    dtr = drivetrain or Drivetrain()
    R, N = np.broadcast_arrays(np.asarray(R, float), np.asarray(N, float))
    shape = R.shape
    R, N = R.ravel().copy(), N.ravel().copy()
    m = R.size
    n_steps = int(round(duration / dt))

    eta = dtr.eta
    j_tot = inertia_scale * (gen.J + dtr.J + turbine.J * N ** 2)
    j_gen = inertia_scale * gen.J

    w = np.zeros(m)
    acc = np.zeros((6, m))    # turbine work, gearbox, no-load, brush, copper, load
    p_prev = np.zeros((6, m))
    peaks = np.zeros((5, m))  # coupling torque, V, EMF, I, w
    stride = max(1, int(round(0.1 / dt)))
    marks = [np.zeros(m)]     # cumulative load energy every 0.1 s
    tr = {k: [np.zeros(m)] for k in ("rpm_gen", "rpm_turb", "V", "I", "P_load",
                                     "T_coupling", "T_turbine")} if traces else None

    for k in range(n_steps):
        t1 = (k + 1) * dt
        w0 = w
        for _ in range(newton):
            tau, dtau = turbine.torque(t1, N * w)
            eff = np.where(tau >= 0, eta, 1 / eta)
            f = eff * N * tau - gen.torque(w, R)
            df = np.minimum(eff * N * N * dtau - gen.torque_slope(w, R), 0.0)
            w_new = np.maximum(w - (j_tot * (w - w0) - dt * f) / np.maximum(j_tot - dt * df, 1e-12), 0.0)
            step = np.abs(w_new - w).max()
            w = w_new
            if step < 1e-9:
                break

        tau, _ = turbine.torque(t1, N * w)
        eff = np.where(tau >= 0, eta, 1 / eta)
        i = gen.current(w, R)
        p_turb = tau * N * w
        p = np.stack((p_turb, p_turb - eff * N * tau * w, gen.drag(w) * w,
                      i * gen.v_brush, i * i * gen.rw, i * i * R))
        acc += 0.5 * (p_prev + p) * dt
        p_prev = p
        t_c = gen.kt * i + gen.drag(w) * (w > 0) + j_gen * (w - w0) / dt
        np.maximum(peaks, np.stack((t_c, i * R, gen.ke * w, i, w)), out=peaks)
        if (k + 1) % stride == 0:
            marks.append(acc[5].copy())
        if traces:
            for key, val in (("rpm_gen", w / RPM), ("rpm_turb", N * w / RPM), ("V", i * R),
                             ("I", i), ("P_load", i * i * R), ("T_coupling", t_c),
                             ("T_turbine", tau)):
                tr[key].append(val.copy())

    marks = np.array(marks)
    win = int(round(1.0 / (stride * dt)))
    if marks.shape[0] > win:
        peak_1s = (marks[win:] - marks[:-win]).max(axis=0) / (win * stride * dt)
    else:
        peak_1s = acc[5] / duration

    if traces:
        tr = {key: np.array(val).reshape((n_steps + 1,) + shape) for key, val in tr.items()}
        tr["t"] = np.arange(n_steps + 1) * dt

    rs = lambda a: np.asarray(a).reshape(shape)
    return SimResult(
        R=rs(R), N=rs(N), energy=rs(acc[5]), peak_1s=rs(peak_1s),
        ke_end=rs(0.5 * j_tot * w ** 2), t_coupling_peak=rs(peaks[0]), v_peak=rs(peaks[1]),
        emf_peak=rs(peaks[2]), i_peak=rs(peaks[3]), rpm_gen_peak=rs(peaks[4] / RPM),
        rpm_gen_end=rs(w / RPM), rpm_turb_peak=rs(N * peaks[4] / RPM),
        w_turbine=rs(acc[0]), e_gearbox=rs(acc[1]), e_noload=rs(acc[2]),
        e_brush=rs(acc[3]), e_copper=rs(acc[4]), traces=tr)
