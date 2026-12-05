"""Gearbox between turbine and generator. The ratio N itself is a search variable."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Drivetrain:
    eta: float = 0.92  # ASSUMED gearbox efficiency
    J: float = 0.0     # gearbox inertia referred to the generator shaft, kg m^2
