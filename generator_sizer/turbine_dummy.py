"""Dummy turbine: the drop-in slot for the turbine performance analyzer.

The sizer calls ONE function, named in the input file:

    turbine:
      source: python
      function: "turbine_dummy:build"     # module:function
      ...any parameters the function wants...

That function receives the whole `turbine:` section as a dict and returns a
gensizer Turbine: shaft torque [N m] on the TURBINE shaft as a function of time
into the run [s] and speed [rad/s], plus rotor inertia [kg m^2] and max speed.

To drop in the real analyzer: copy this file, keep the signature `build(params)`,
replace the body, and point `function:` at it. Nothing else in the sizer changes.
Two ways to return the turbine are shown; they give the same answer here.

The numbers below are DUMMY values, not a design.
"""
import numpy as np

from gensizer import RPM, LinearTurbine, MapTurbine

NOTE = "Turbine curves are DUMMY values (turbine_dummy.py), not a real design"


def _ramps(p):
    """Stall torque and free speed falling in straight lines as the tank empties."""
    t = np.array([0.0, p.get("duration_s", 30.0)])
    stall = np.array([p.get("stall_torque_start_Nm", 0.87), p.get("stall_torque_end_Nm", 0.39)])
    free = np.array([p.get("free_rpm_start", 17050.0), p.get("free_rpm_end", 14360.0)]) * RPM
    return t, stall, free


def build(p):
    """Way 1: a straight torque-speed line, given as stall torque(t) and free speed(t)."""
    t, stall, free = _ramps(p)
    turbine = LinearTurbine(t, stall, free, J=p.get("inertia_gm2", 3.0) * 1e-3,
                            omega_max=p.get("max_rpm", np.inf) * RPM)
    turbine.note = NOTE
    return turbine


def build_from_function(p):
    """Way 2: any function torque(t, omega), sampled onto a grid. Use this when the
    analyzer computes torque from blade geometry and the curve is not a straight line."""
    t, stall, free = _ramps(p)

    def torque(time, omega):  # <- the analyzer's own calculation goes here
        ts, wf = np.interp(time, t, stall), np.interp(time, t, free)
        return ts * (1 - omega / wf)

    times = np.linspace(t[0], t[-1], 31)            # every second
    speeds = np.linspace(0.0, 1.2 * free.max(), 25)  # stall to past free speed
    turbine = MapTurbine.from_callable(torque, times, speeds, J=p.get("inertia_gm2", 3.0) * 1e-3,
                                       omega_max=p.get("max_rpm", np.inf) * RPM)
    turbine.note = NOTE
    return turbine
