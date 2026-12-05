"""Generator + load half of the design: a brushed PM DC machine into a resistor.

It is a stateless brake. For a shaft speed omega [rad/s] and load R [ohm]:

    EMF      E = ke * omega
    current  I = max(0, E - v_brush) / (rw + R)
    torque   T = kt * I + t_nl          (t_nl: friction + iron, taken constant)
    scored   P = I^2 * R = V^2 / R

Its two curves are torque vs speed and efficiency vs speed (Generator.curves).
Armature inductance is ignored (L/R is milliseconds). All functions accept
floats or numpy arrays.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Generator:
    name: str
    kv: float        # back-EMF constant, V per rpm (datasheet)
    kt: float        # torque constant, N m / A
    rw: float        # armature resistance, ohm
    t_nl: float      # no-load torque, N m
    i_cont: float    # continuous current, A
    v_rated: float   # rated armature voltage, V
    J: float         # rotor inertia, kg m^2
    v_brush: float = 2.0  # total brush drop, V

    @property
    def ke(self):
        """Back-EMF constant in V s / rad."""
        return self.kv * 60 / (2 * math.pi)

    # ---- the brake: speed in, torque out ------------------------------------
    def current(self, omega, R):
        return np.maximum(self.ke * omega - self.v_brush, 0.0) / (self.rw + R)

    def torque(self, omega, R):
        """Braking torque at the generator shaft, N m."""
        return self.kt * self.current(omega, R) + self.t_nl

    def torque_slope(self, omega, R):
        """d torque / d omega, N m s / rad (zero below the brush cut-in speed)."""
        return np.where(self.ke * omega > self.v_brush, self.kt * self.ke / (self.rw + R), 0.0)

    def electrical(self, omega, R):
        """Everything at one operating point: V, I, powers [W] and efficiency."""
        omega = np.asarray(omega, float)
        i = self.current(omega, R)
        p_shaft = (self.kt * i + self.t_nl) * omega
        p_load = i * i * R
        with np.errstate(divide="ignore", invalid="ignore"):
            eff = np.where(p_shaft > 0, p_load / p_shaft, 0.0)
        return {"I": i, "V": i * R, "emf": self.ke * omega, "p_load": p_load,
                "p_copper": i * i * self.rw, "p_brush": i * self.v_brush,
                "p_noload": self.t_nl * omega, "p_shaft": p_shaft, "efficiency": eff}

    def max_speed(self, R):
        """Highest speed inside the ratings for load R, and which rating stops it."""
        w_voltage = self.v_rated / self.ke
        w_current = (self.i_cont * (self.rw + R) + self.v_brush) / self.ke
        return (w_voltage, "voltage") if w_voltage <= w_current else (w_current, "current")

    def curves(self, R, omega=None, n=300):
        """The two generator curves for a load R: torque vs speed and efficiency
        vs speed, from standstill to the first rating reached (voltage or current).
        Also returns V, I and the power split at every speed."""
        w_max, limit = self.max_speed(R)
        if omega is None:
            omega = np.linspace(0.0, w_max, n)
        out = self.electrical(omega, R)
        out.update(omega=omega, rpm=omega * 60 / (2 * math.pi), torque=self.torque(omega, R),
                   limit=limit, efficiency_ceiling=self.ke * R / (self.kt * (self.rw + R)))
        return out

    # ---- solved in isolation: best way to absorb a given shaft power ---------
    def best_speed(self, p_shaft, i_max=None, v_max=None, n=4000):
        """Speed and load R that turn shaft power p_shaft [W] into the most load power.

        Slow -> high current -> copper and brush loss. Fast -> friction loss.
        Returns the best point plus the whole efficiency-vs-speed curve at this power."""
        i_max = self.i_cont if i_max is None else i_max
        v_max = self.v_rated if v_max is None else v_max
        omega = np.linspace(1e-3, min(p_shaft / self.t_nl, v_max / self.ke), n)
        i = (p_shaft / omega - self.t_nl) / self.kt
        v = self.ke * omega - self.v_brush - i * self.rw
        ok = (i > 0) & (v > 0) & (i <= i_max)
        p_load = np.where(ok, v * i, 0.0)
        if not ok.any():
            raise ValueError(f"{self.name} cannot absorb {p_shaft:.0f} W within its limits")
        k = int(np.argmax(p_load))
        return {"omega": float(omega[k]), "R": float(v[k] / i[k]), "V": float(v[k]),
                "I": float(i[k]), "p_load": float(p_load[k]),
                "efficiency": float(p_load[k] / p_shaft),
                "curve": {"omega": omega, "efficiency": p_load / p_shaft}}


LB_IN2 = 2.926e-4  # kg m^2 per lb in^2

BALDOR_1HP = Generator("Baldor CDP3450 1 hp", 0.0333, 0.318, 0.425, 0.22, 9.7, 90.0,
                       J=15.0 * LB_IN2)        # J ASSUMED (about half the 2 hp rotor)
BALDOR_2HP = Generator("Baldor CDP3590 2 hp", 0.0715, 0.682, 0.494, 0.48, 10.0, 180.0,
                       J=30.34 * LB_IN2)       # J from the Baldor info packet
PITTMAN_12V = Generator("Pittman 14203S010 12 V", 0.00342, 0.0327, 0.37, 0.011, 4.5, 12.0,
                        J=1.4e-5, v_brush=1.0)  # J, v_brush ASSUMED; v_rated from the name
PITTMAN_24V = Generator("Pittman 14203S009 24 V", 0.00685, 0.0654, 1.38, 0.011, 2.8, 24.0,
                        J=1.4e-5, v_brush=1.0)  # J, v_brush ASSUMED; v_rated from the name

CATALOG = (BALDOR_1HP, BALDOR_2HP, PITTMAN_12V, PITTMAN_24V)
BY_KEY = {"1hp": BALDOR_1HP, "2hp": BALDOR_2HP, "pittman12": PITTMAN_12V, "pittman24": PITTMAN_24V}
