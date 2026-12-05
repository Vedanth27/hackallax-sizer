"""Stand-in for the turbine sizer until the real one exists.

This is the only file on the electrical side that knows about pressure: it runs
the old air model (air.py: tank -> hose -> QD -> nozzle) and turns it into the
turbine contract (stall torque and free speed against time). Everything here is
ASSUMED turbine performance; swap it for the turbomachinery lead's output.
"""
import functools

import numpy as np

import air as AIR
from gensizer import RPM, LinearTurbine


@functools.lru_cache(maxsize=None)
def _blowdown(duration, p0_psig, nozzle_area):
    """The air model takes a second or two, so each distinct blowdown is run once."""
    return AIR.blowdown(duration=duration, dt=0.05, p0_psig=p0_psig, nozzle_area=nozzle_area)


def placeholder_turbine(eta=0.25, free_rpm0=17050.0, J=3e-3, omega_max=np.inf,
                        p0_psig=None, nozzle_area=None, duration=30.0):
    """Linear torque-speed turbine, same assumptions as model.py.

    eta        ASSUMED peak shaft power / isentropic air power at the inlet
    free_rpm0  ASSUMED free speed at t = 0 on the turbine shaft; scales with
               jet velocity as the tank empties
    J          ASSUMED rotor inertia, kg m^2
    """
    b = _blowdown(duration, p0_psig, nozzle_area)
    dh = np.array([AIR.dh(p) for p in b["p_in"]])
    p_isen = b["mdot"] * dh
    free = free_rpm0 * RPM * np.sqrt(dh / dh[0])
    return LinearTurbine.from_power(b["t"], eta * p_isen, free, J, omega_max)
