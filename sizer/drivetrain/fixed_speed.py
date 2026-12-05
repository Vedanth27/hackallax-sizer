"""Turbine-only scoring: shaft held at design rpm, 'electrical' power = shaft power.

Use this to optimise the fluids + turbine side without a drivetrain model.
"""
from __future__ import annotations

import numpy as np

from sizer.interfaces import DrivetrainResult, TurbineShaftModel, rolling_peak


def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult:
    rpm = shaft.design.rpm
    t = shaft.time[shaft.time <= shaft.duration]
    power = np.array([max(shaft.power(ti, rpm), 0.0) for ti in t])
    energy = float(np.trapezoid(power, t))
    return DrivetrainResult(time=t, turbine_rpm=np.full_like(t, rpm), shaft_power=power, electrical_power=power,
                            energy_j=energy, average_power_w=energy / shaft.duration,
                            peak_1s_power_w=rolling_peak(t, power))
