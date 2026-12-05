"""Supply line (tank -> turbine) models.

Two interchangeable models, picked by `fluids.supply_line.model`:

  cda   Single lumped compressible orifice with a combined effective area CdA.
        Get CdA from tank-blowdown test data:  python fit_cda.py

  hose  0-D physical model from hose lengths, IDs and fittings. Adiabatic
        compressible pipe flow with friction (Fanno), choking included.
        Minor losses (QD, fittings) are folded in as equivalent f*L/D, all
        referred to the smallest bore. Friction factor from Haaland (Re, roughness).

Both expose a FullFlow component with the same wiring: upstream total P/T,
downstream static P, mass_flow out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from sizer.config import MM, UM


# -----------------------------------------------------------------------------
# Combined-CdA model
# -----------------------------------------------------------------------------
def cda_area(line_cfg: dict) -> float:
    """Effective flow area Cd*A [m^2] for model 'cda'."""
    c = line_cfg["cda"]
    if c.get("cda_mm2") is not None:
        return float(c["cda_mm2"]) * MM**2
    if c.get("cv") is not None:
        return 18.0 * float(c["cv"]) * MM**2  # ISO 6358 rule of thumb: S[mm^2] ~= 18 Cv
    d = float(c["effective_diameter_mm"]) * MM
    return float(c["discharge_coefficient"]) * math.pi / 4 * d**2


def choked_mass_flow(cda: float, p0, T0, gamma=1.4, R=287.05):
    """Ideal-gas orifice flow (choked or subsonic) -- vectorised numpy helper, used by the fit."""
    return orifice_mass_flow(cda, p0, T0, 0.0, gamma, R)


def orifice_mass_flow(cda, p0, T0, pb, gamma=1.4, R=287.05):
    p0 = np.asarray(p0, dtype=float)
    pr = np.clip(np.asarray(pb, dtype=float) / np.maximum(p0, 1e-9), 0.0, 1.0)
    g = gamma
    pr_crit = (2 / (g + 1)) ** (g / (g - 1))
    choked = np.sqrt(g / (R * T0) * (2 / (g + 1)) ** ((g + 1) / (g - 1)))
    sub = np.sqrt(np.maximum(2 * g / (R * T0 * (g - 1)) * (pr ** (2 / g) - pr ** ((g + 1) / g)), 0.0))
    return cda * p0 * np.where(pr <= pr_crit, choked, sub)


# -----------------------------------------------------------------------------
# Hose model: geometry -> resistance
# -----------------------------------------------------------------------------
@dataclass
class HoseGeometry:
    segments: list[dict]        # each: length [m], diameter [m], roughness [m]
    minor_k_ref: float          # sum of fitting K, referred to the reference bore
    ref_diameter: float         # m (smallest bore)

    @property
    def ref_area(self) -> float:
        return math.pi / 4 * self.ref_diameter**2

    def resistance(self, mdot: float, mu: float) -> float:
        """Total f*L/D + sum K referred to the reference bore, at this mass flow."""
        total = self.minor_k_ref
        for s in self.segments:
            D = s["diameter"]
            re = 4 * abs(mdot) / (math.pi * D * mu)
            total += haaland(re, s["roughness"] / D) * s["length"] / D * (self.ref_diameter / D) ** 4
        return total


def haaland(re: float, rel_rough: float) -> float:
    if re < 2300:
        return 64.0 / max(re, 1.0)
    return (-1.8 * math.log10((rel_rough / 3.7) ** 1.11 + 6.9 / re)) ** -2


def k_from_cv(cv: float, diameter_m: float) -> float:
    """Resistance coefficient of a component with flow coefficient Cv, referred to bore d."""
    d_in = diameter_m / 0.0254
    return 891.0 * d_in**4 / cv**2


def hose_geometry(line_cfg: dict) -> HoseGeometry:
    h = line_cfg["hose"]
    segs = [dict(length=float(s["length_m"]), diameter=float(s["id_mm"]) * MM,
                 roughness=float(s.get("roughness_um", 5.0)) * UM, name=s.get("name", ""))
            for s in h["segments"]]
    d_ref = min(s["diameter"] for s in segs)
    k_ref = 0.0
    for fit in h.get("fittings") or []:
        d = float(fit.get("id_mm", d_ref / MM)) * MM
        k = k_from_cv(float(fit["cv"]), d) if fit.get("cv") is not None else float(fit["k"])
        k_ref += k * (d_ref / d) ** 4
    return HoseGeometry(segments=segs, minor_k_ref=k_ref, ref_diameter=d_ref)


def sutherland_mu(T: float) -> float:
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


# -----------------------------------------------------------------------------
# Fanno flow: reduced mass flow table  mbar(K, pb/p0) = mdot*sqrt(R*T0)/(p0*A)
# -----------------------------------------------------------------------------
def _fanno_fld(M, g):
    return (1 - M**2) / (g * M**2) + (g + 1) / (2 * g) * math.log((g + 1) * M**2 / (2 + (g - 1) * M**2))


def _p_over_pstar(M, g):
    return math.sqrt((g + 1) / (2 + (g - 1) * M**2)) / M


def _mbar_from_M1(M1, g):
    # isentropic entrance from stagnation to M1
    return M1 * math.sqrt(g) * (1 + 0.5 * (g - 1) * M1**2) ** (-(g + 1) / (2 * (g - 1)))


def fanno_reduced_flow(K: float, pr: float, g: float) -> float:
    """Reduced flow for a duct of resistance K (= fL/D + sum K) with back-pressure ratio pr = pb/p0."""
    if pr >= 1.0:
        return 0.0
    M1_max = brentq(lambda M: _fanno_fld(M, g) - K, 1e-8, 1.0 - 1e-12)
    p1_over_p0 = lambda M: (1 + 0.5 * (g - 1) * M**2) ** (-g / (g - 1))  # noqa: E731
    pstar_choked = p1_over_p0(M1_max) / _p_over_pstar(M1_max, g)
    if pr <= pstar_choked:
        return _mbar_from_M1(M1_max, g)

    def exit_pr(M1):
        fld2 = _fanno_fld(M1, g) - K
        M2 = 1.0 - 1e-12 if fld2 <= 0 else brentq(lambda M: _fanno_fld(M, g) - fld2, M1, 1.0 - 1e-12)
        return p1_over_p0(M1) * _p_over_pstar(M2, g) / _p_over_pstar(M1, g)

    M1 = brentq(lambda M: exit_pr(M) - pr, 1e-8, M1_max * (1 - 1e-9))
    return _mbar_from_M1(M1, g)


class FannoTable:
    """Pre-tabulated mbar(K, pb/p0) so the FullFlow residual stays cheap."""

    def __init__(self, gamma: float, k_min=0.5, k_max=5000.0, nk=40, npr=80):
        self.gamma = gamma
        self.logk = np.linspace(math.log(k_min), math.log(k_max), nk)
        self.pr = np.linspace(0.0, 1.0, npr)
        table = np.array([[fanno_reduced_flow(math.exp(lk), p, gamma) for p in self.pr] for lk in self.logk])
        self._interp = RegularGridInterpolator((self.logk, self.pr), table, bounds_error=False, fill_value=None)

    def __call__(self, K: float, pr: float) -> float:
        lk = min(max(math.log(max(K, 1e-9)), self.logk[0]), self.logk[-1])
        return float(self._interp([[lk, min(max(pr, 0.0), 1.0)]])[0])


def hose_mass_flow(geom: HoseGeometry, table: FannoTable, p0: float, T0: float, pb: float, R: float) -> float:
    """Mass flow through the hose, iterating friction factor on Reynolds number."""
    mu = sutherland_mu(T0)
    scale = p0 * geom.ref_area / math.sqrt(R * T0)
    mdot = 0.5 * scale * 0.5
    for _ in range(6):
        K = geom.resistance(mdot, mu)
        new = table(K, pb / p0) * scale
        if abs(new - mdot) < 1e-7 * max(new, 1e-9):
            mdot = new
            break
        mdot = new
    return mdot


def equivalent_cda(geom: HoseGeometry, table: FannoTable, p0: float, T0: float, R: float, g: float) -> float:
    """CdA of an ideal choked orifice that passes the same flow as the hose discharging to vacuum."""
    mdot = hose_mass_flow(geom, table, p0, T0, 0.0, R)
    return float(mdot / choked_mass_flow(1.0, p0, T0, g, R))


# -----------------------------------------------------------------------------
# FullFlow component for the hose model
# -----------------------------------------------------------------------------
def make_fanno_component():
    from fullflow import Component

    class FannoHose(Component):
        """Adiabatic compressible hose with friction + minor losses (choking included)."""

        def __init__(self, name, network, upstream_total_pressure, upstream_total_temperature,
                     downstream_pressure, mass_flow, gas_constant, geometry, table):
            self._geometry = geometry
            self._table = table
            # FullFlow wires only State/float arguments; keep the python objects out of setup().
            del geometry, table
            self.setup()

        def evaluate_states(self):
            p0 = self.upstream_total_pressure.value
            T0 = self.upstream_total_temperature.value
            pb = self.downstream_pressure.value
            R = self.gas_constant.value
            sign = 1.0 if p0 >= pb else -1.0
            hi, lo = max(p0, pb), min(p0, pb)
            self.mass_flow.value = sign * hose_mass_flow(self._geometry, self._table, hi, T0, lo, R)

    return FannoHose
