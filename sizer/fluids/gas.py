"""Gas property models usable by FullFlow's Lookup.

thermoprop's ideal-gas air (PYroMat ig.air) is only valid down to 200 K, but an
adiabatic tank blowdown and the turbine expansion go well below that. Air is
very nearly calorically perfect from 100-300 K (cp varies < 1%), so the default
is a calorically perfect gas with constant cp. Set fluids.gas_model: thermoprop
to use thermoprop instead.
"""
from __future__ import annotations

GASES = {"air": (287.05, 1.4)}  # R [J/kg/K], gamma


class PerfectGas:
    """Calorically perfect ideal gas. Enthalpy/internal energy referenced to 0 K."""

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


def property_class(fluids_cfg: dict):
    model = fluids_cfg.get("gas_model", "perfect")
    if model == "perfect":
        return PerfectGas
    if model == "thermoprop":
        from thermoprop import IdealGas
        return IdealGas
    raise ValueError(f"fluids.gas_model must be 'perfect' or 'thermoprop', got '{model}'")
