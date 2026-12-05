from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sizer.pipeline import CaseResult  # noqa: E402


def plot_case(case: CaseResult, path: Path) -> None:
    f, d, e, s = case.fluids, case.design, case.drivetrain, case.shaft
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    a = ax[0, 0]
    a.plot(f.time, f.tank_pressure / 1e5, label="tank")
    a.plot(f.time, f.inlet_total_pressure / 1e5, label="nozzle inlet")
    a.set(xlabel="time [s]", ylabel="pressure [bar abs]", title="Blowdown pressures")
    a2 = a.twinx()
    a2.plot(f.time, f.mass_flow * 1e3, "k--", label="mdot")
    a2.set_ylabel("mass flow [g/s]")
    a.legend(loc="upper right")

    a = ax[0, 1]
    a.plot(f.time, f.tank_temperature, label="tank / inlet T0")
    a.set(xlabel="time [s]", ylabel="temperature [K]", title="Temperature")
    a.legend()

    a = ax[1, 0]
    a.plot(f.time, f.isentropic_power(), label="isentropic available")
    a.plot(e.time, e.shaft_power, label="turbine shaft")
    a.plot(e.time, e.electrical_power, label="electrical (load)")
    a.set(xlabel="time [s]", ylabel="power [W]",
          title=f"Power — {e.energy_j / 1e3:.1f} kJ, avg {e.average_power_w:.0f} W, peak1s {e.peak_1s_power_w:.0f} W")
    a.legend()

    a = ax[1, 1]
    rpm = np.linspace(0, 2.2 * d.rpm, 100)
    for t in (0.0, s.duration / 2, s.duration):
        a.plot(rpm, [s.torque(t, r) for r in rpm], label=f"turbine torque t={t:.0f}s")
    a.plot(e.turbine_rpm, e.shaft_power / np.maximum(e.turbine_rpm * np.pi / 30, 1e-9), "k.", ms=2,
           label="operating trajectory")
    a.axvline(d.rpm, color="gray", ls=":", label="design rpm")
    a.set(xlabel="turbine rpm", ylabel="torque [N m]", title="Torque-speed", ylim=(0, None))
    a.legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
