"""Turbine contract: the ONLY thing the generator sizer knows about the air side.

The turbine sizer owns tank, hose, pressure and blowdown rules. It hands over the
turbine's shaft behaviour during the 30 s run, on the TURBINE shaft (before the
gearbox), in SI units:

    torque(t, omega)  shaft torque [N m] at time t [s] and speed omega [rad/s]
    J                 rotor inertia [kg m^2]
    omega_max         burst / bearing speed limit [rad/s]

Assumption (stated to the turbine lead): the torque history does not depend on
how the generator loads the shaft, i.e. air flow is set by the nozzles, not by
rotor speed. True for an impulse turbine with choked or near-choked nozzles.

Three ways to deliver it:
    LinearTurbine   stall torque(t) and free speed(t): straight torque-speed line
    MapTurbine      torque table on a (t, omega) grid, e.g. from a CSV
    MapTurbine.from_callable   samples any Python function torque(t, omega)
"""
import csv
import math

import numpy as np

RPM = 2 * math.pi / 60  # rad/s per rpm


class Turbine:
    J = 0.0
    omega_max = math.inf

    def torque(self, t, omega):
        """Return (torque, d torque / d omega) for an array of speeds at time t."""
        raise NotImplementedError

    def scaled(self, torque=1.0, speed=1.0):
        """Copy with torque and speed axes scaled (robustness studies)."""
        raise NotImplementedError

    @property
    def free_speed(self):
        """Highest free-running speed during the run [rad/s] (sets gear search range)."""
        raise NotImplementedError


class LinearTurbine(Turbine):
    """T = stall_torque(t) * (1 - omega / free_speed(t)).

    The line continues below zero above free speed: a rotor spinning faster than
    the jets brakes. t, stall_torque, free_speed are arrays of equal length
    (scalars allowed for a constant turbine)."""

    def __init__(self, t, stall_torque, free_speed, J, omega_max=math.inf):
        self.t = np.atleast_1d(np.asarray(t, float))
        self.stall = np.broadcast_to(np.asarray(stall_torque, float), self.t.shape).copy()
        self.free = np.broadcast_to(np.asarray(free_speed, float), self.t.shape).copy()
        self.J = float(J)
        self.omega_max = float(omega_max)

    @classmethod
    def constant(cls, stall_torque, free_speed, J, omega_max=math.inf):
        return cls([0.0], stall_torque, free_speed, J, omega_max)

    @classmethod
    def from_power(cls, t, peak_power, free_speed, J, omega_max=math.inf):
        """From peak shaft power [W] and free speed: stall torque = 4 P / omega_free."""
        p = np.asarray(peak_power, float)
        wf = np.asarray(free_speed, float)
        return cls(t, 4 * p / np.maximum(wf, 1e-9), wf, J, omega_max)

    def torque(self, t, omega):
        ts = float(np.interp(t, self.t, self.stall))
        wf = max(float(np.interp(t, self.t, self.free)), 1e-9)
        k = ts / wf
        return ts - k * omega, -k

    def scaled(self, torque=1.0, speed=1.0):
        return LinearTurbine(self.t, self.stall * torque, self.free * speed, self.J,
                             self.omega_max)

    @property
    def free_speed(self):
        return float(self.free.max())


class MapTurbine(Turbine):
    """Torque table torque[i_t, i_omega] on grids t [s] and omega [rad/s].

    Bilinear interpolation; linear extrapolation in speed past the grid ends,
    held constant in time outside the t grid."""

    def __init__(self, t, omega, torque, J, omega_max=math.inf):
        self.t = np.asarray(t, float)
        self.omega = np.asarray(omega, float)
        self.table = np.asarray(torque, float)
        if self.table.shape != (self.t.size, self.omega.size):
            raise ValueError("torque table must have shape (len(t), len(omega))")
        if self.omega.size < 2:
            raise ValueError("need at least two speeds")
        self.J = float(J)
        self.omega_max = float(omega_max)
        self._cache_t = None

    @classmethod
    def from_csv(cls, path, J, omega_max=math.inf):
        """CSV columns: t_s, rpm, torque_Nm on a full grid (every t has every rpm)."""
        with open(path, newline="") as fh:
            rows = [(float(r["t_s"]), float(r["rpm"]), float(r["torque_Nm"]))
                    for r in csv.DictReader(fh)]
        ts = sorted({r[0] for r in rows})
        rpms = sorted({r[1] for r in rows})
        table = np.full((len(ts), len(rpms)), np.nan)
        for t, rpm, tq in rows:
            table[ts.index(t), rpms.index(rpm)] = tq
        if np.isnan(table).any():
            raise ValueError("turbine CSV is not a full t x rpm grid")
        return cls(ts, np.array(rpms) * RPM, table, J, omega_max)

    @classmethod
    def from_callable(cls, fn, t, omega, J, omega_max=math.inf):
        """Sample fn(t, omega) -> torque [N m] on the given grids."""
        table = [[float(fn(ti, wi)) for wi in omega] for ti in t]
        return cls(t, omega, table, J, omega_max)

    def _row(self, t):
        if t != self._cache_t:
            if self.t.size == 1:
                row = self.table[0]
            else:
                i = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, self.t.size - 2))
                f = float(np.clip((t - self.t[i]) / (self.t[i + 1] - self.t[i]), 0.0, 1.0))
                row = (1 - f) * self.table[i] + f * self.table[i + 1]
            self._cache_row = row
            self._cache_slope = np.diff(row) / np.diff(self.omega)
            self._cache_t = t
        return self._cache_row, self._cache_slope

    def torque(self, t, omega):
        row, slope = self._row(t)
        i = np.clip(np.searchsorted(self.omega, omega, side="right") - 1, 0, self.omega.size - 2)
        return row[i] + slope[i] * (omega - self.omega[i]), slope[i]

    def scaled(self, torque=1.0, speed=1.0):
        return MapTurbine(self.t, self.omega * speed, self.table * torque, self.J,
                          self.omega_max)

    @property
    def free_speed(self):
        best = 0.0
        for row in self.table:
            if row[0] <= 0:
                continue
            neg = np.nonzero(row <= 0)[0]
            if neg.size == 0:
                wf = self.omega[-1]
            else:
                j = neg[0]
                wf = self.omega[j - 1] + row[j - 1] * (self.omega[j] - self.omega[j - 1]) / (row[j - 1] - row[j])
            best = max(best, float(wf))
        return best or float(self.omega[-1])
