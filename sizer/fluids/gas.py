"""Gas properties.

Default `fluids.gas_model: real` uses CoolProp's reference equation of state for
air (Lemmon et al. 2000, valid down to ~60 K) through thermoprop.Fluid.
thermoprop.IdealGas('air') can't be used: PYroMat's ig.air curve fit only
covers 200-6000 K, and the tank gas and nozzle flow go colder than that.

Why real gas matters here: at tank pressure and cold temperatures cp rises
sharply (16.5 bar: 1031 J/kg/K at 300 K -> 1213 at 150 K) and Z drops to ~0.9.
A perfect gas overpredicts the turbine's isentropic enthalpy drop by ~1%.

`perfect` (constant cp, R=287.05, gamma=1.4) is kept for speed/comparison.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

R_AIR, GAMMA_AIR = 287.05, 1.4
CP_AIR = GAMMA_AIR * R_AIR / (GAMMA_AIR - 1)
GASES = {"air": (R_AIR, GAMMA_AIR)}
COOLPROP_NAMES = {"air": "Air"}


class PerfectGas:
    """Calorically perfect ideal gas, FullFlow-Lookup compatible. h, u referenced to 0 K."""

    def __init__(self, name: str = "air", pressure: float | None = None, temperature: float | None = None):
        self.name = name
        self.gas_constant, self.specific_heat_ratio = GASES[name]
        self.cp = self.specific_heat_ratio * self.gas_constant / (self.specific_heat_ratio - 1)
        self.cv = self.cp - self.gas_constant
        self.pressure = float(pressure)
        self.temperature = float(temperature)
        self.density = self.pressure / (self.gas_constant * self.temperature)
        self.enthalpy = self.cp * self.temperature
        self.internal_energy = self.cv * self.temperature


def lookup_spec(gas_model: str, gas_name: str):
    """(property class, name argument) for FullFlow's Lookup."""
    if gas_model == "real":
        from thermoprop import Fluid
        return Fluid, COOLPROP_NAMES[gas_name]
    if gas_model == "perfect":
        return PerfectGas, gas_name
    raise ValueError(f"fluids.gas_model must be 'real' or 'perfect', got '{gas_model}'")


@lru_cache(maxsize=4)
def _state(coolprop_name: str):
    import CoolProp
    return CoolProp.AbstractState("HEOS", coolprop_name)


def isentropic_enthalpy_drop(p0, T0, p_exit, gas_model: str = "real", gas_name: str = "air") -> np.ndarray:
    """Isentropic enthalpy drop [J/kg] expanding from total (p0, T0) to static p_exit. Vectorised."""
    p0, T0 = np.broadcast_arrays(np.asarray(p0, float), np.asarray(T0, float))
    pe = np.broadcast_to(np.asarray(p_exit, float), p0.shape)
    if gas_model == "perfect":
        R, g = GASES[gas_name]
        return g * R / (g - 1) * T0 * (1 - (pe / p0) ** ((g - 1) / g))
    import CoolProp
    st = _state(COOLPROP_NAMES[gas_name])
    out = np.empty(p0.shape)
    for i in np.ndindex(p0.shape):
        if pe[i] >= p0[i]:
            out[i] = 0.0
            continue
        st.update(CoolProp.PT_INPUTS, p0[i], T0[i])
        h0, s0 = st.hmass(), st.smass()
        st.update(CoolProp.PSmass_INPUTS, pe[i], s0)
        out[i] = h0 - st.hmass()
    return out
