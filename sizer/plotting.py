from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sizer.pipeline import CaseResult  # noqa: E402

RPM_TO_RAD = np.pi / 30


def plot_case(case: CaseResult, path: Path) -> None:
    f, d, s, m = case.fluids, case.design, case.shaft, case.map
    met = m.metrics
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))

    a = ax[0, 0]
    a.plot(f.time, f.tank_pressure / 1e5, label="tank")
    if "regulator_outlet_pressure" in f.meta:
        a.plot(f.time, np.asarray(f.meta["regulator_outlet_pressure"]) / 1e5, label="regulator outlet")
    a.plot(f.time, f.inlet_total_pressure / 1e5, label="nozzle inlet")
    a.set(xlabel="time [s]", ylabel="pressure [bar abs]", title="Blowdown")
    a2 = a.twinx()
    a2.plot(f.time, f.mass_flow * 1e3, "k--", lw=1, label="mass flow")
    a2.set_ylabel("mass flow [g/s] (dashed)")
    a.legend(loc="upper right", fontsize=8)

    a = ax[0, 1]
    n_best, n_des = met["best_constant_rpm"], met["design_rpm"]
    p_best = np.maximum(s.stall_torque * (1 - n_best / s.runaway_rpm), 0) * n_best * RPM_TO_RAD
    p_des = np.maximum(s.stall_torque * (1 - n_des / s.runaway_rpm), 0) * n_des * RPM_TO_RAD
    a.plot(f.time, f.isentropic_power(), label="isentropic available")
    a.plot(f.time, s.stall_torque * s.runaway_rpm / 4 * RPM_TO_RAD,
           label=f"max-power tracking ({met['energy_max_power_tracking_j'] / 1e3:.1f} kJ)")
    a.plot(f.time, p_best, label=f"best constant {n_best:.0f} rpm ({met['energy_best_constant_rpm_j'] / 1e3:.1f} kJ)")
    a.plot(f.time, p_des, "--", label=f"design {n_des:.0f} rpm ({met['energy_design_rpm_j'] / 1e3:.1f} kJ)")
    if case.drivetrain is not None:
        a.plot(case.drivetrain.time, case.drivetrain.electrical_power, label="electrical (drivetrain model)")
    a.set(xlabel="time [s]", ylabel="power [W]", title="Turbine shaft power")
    a.legend(fontsize=8)

    times = [0.0, s.duration / 3, 2 * s.duration / 3, s.duration]
    for a, qty, label in ((ax[1, 0], m.power, "power [W]"), (ax[1, 1], m.torque, "torque [N m]")):
        for t in times:
            k = int(np.argmin(np.abs(m.time - t)))
            a.plot(m.rpm, qty[k], label=f"t = {m.time[k]:.0f} s")
        a.axvline(n_best, color="k", ls=":", lw=1, label="best constant rpm")
        a.axvline(n_des, color="gray", ls="--", lw=1, label="design rpm")
        a.set(xlabel="turbine rpm", ylabel=label, title=f"Turbine map: {label.split(' ')[0]} vs rpm", ylim=(0, None))
        a.legend(fontsize=8)

    fig.suptitle(f"{d.message} | eta_ts {d.eta_ts:.2f} at design | D_tip {d.geometry.get('D_tip', 0) * 1e3:.0f} mm",
                 fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
