"""Air side: 15 gal tank -> 25 ft flex hose -> 1/4" industrial QD -> turbine nozzle.
All hose/QD numbers ASSUMED until the organisers' data arrives."""
import math
import numpy as np

R_AIR, CP, GAMMA, T_AIR, P_AMB, PSI = 287.0, 1005.0, 1.4, 293.0, 101.3e3, 6894.76
PHI = math.sqrt(GAMMA / R_AIR) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))  # 0.0404
CRIT = (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1))  # 0.528

# ---- ASSUMED until organisers share exact data ----
P0_TANK_PSIG = 120.0     # rule change Dec 5: blowdown starts at 120 psig
V_TANK = 15 * 3.785e-3   # m^3, 15 gal Dewalt
HOSE_LEN = 25 * 0.3048   # m (25 ft, rule)
HOSE_ID = 0.25 * 0.0254  # m, ASSUMED 1/4" ID flex hose
HOSE_F = 0.020           # ASSUMED Darcy friction factor (rubber hose, Re ~ 3e5)
HOSE_K = 1.5             # ASSUMED extra loss coefficient: fittings, bends
QD_AREA = 12e-6          # ASSUMED effective area of QD set (Cd*A), m^2
NOZZLE_AREA = 9e-6       # turbine nozzle throat (Cd*A), m^2: design variable,
                         # ~best for 30 s air energy with a 1/4" x 25 ft hose
POLY_N = 1.0             # tank expansion: 1.0 isothermal (heat from tank walls)


def orifice_mdot(p_up, p_dn, area):
    r = max(p_dn / p_up, CRIT)
    psi = math.sqrt(2 * GAMMA / (GAMMA - 1) * (r ** (2 / GAMMA) - r ** ((GAMMA + 1) / GAMMA)))
    return area * p_up * psi / math.sqrt(R_AIR * T_AIR)


def _solve(f, lo, hi, n=60):
    for _ in range(n):
        m = 0.5 * (lo + hi)
        if f(m) > 0: hi = m
        else: lo = m
    return 0.5 * (lo + hi)


def hose_upstream(p2, mdot):
    """Isothermal pipe flow: pressure at the hose inlet needed to deliver mdot at p2."""
    A = math.pi * HOSE_ID ** 2 / 4
    G2RT = (mdot / A) ** 2 * R_AIR * T_AIR
    k = HOSE_F * HOSE_LEN / HOSE_ID + HOSE_K
    p1 = math.sqrt(p2 ** 2 + G2RT * k)
    for _ in range(20):
        p1 = math.sqrt(p2 ** 2 + G2RT * (k + 2 * math.log(p1 / p2)))
    return p1


def flow(p_tank, nozzle_area=None):
    """Return (mdot, p_turbine_inlet) for a tank pressure (abs, Pa)."""
    nozzle_area = nozzle_area or NOZZLE_AREA
    def chain(p_in):
        m = orifice_mdot(p_in, P_AMB, nozzle_area)
        # QD sits at the engine end: p2 upstream of QD passes m into p_in
        p2 = _solve(lambda p: orifice_mdot(p, p_in, QD_AREA) - m, p_in, p_in * 20 + 1e6)
        return hose_upstream(p2, m) - p_tank
    p_in = _solve(chain, P_AMB * 1.0001, p_tank)
    return orifice_mdot(p_in, P_AMB, nozzle_area), p_in


def blowdown(duration=30.0, dt=0.1, p0_psig=None, nozzle_area=None):
    p0_psig = P0_TANK_PSIG if p0_psig is None else p0_psig
    p0 = p0_psig * PSI + P_AMB
    m0 = p0 * V_TANK / (R_AIR * T_AIR)
    t = np.arange(0, duration + 1e-9, dt)
    out = {k: np.zeros_like(t) for k in ("p_tank", "p_in", "mdot")}
    m = m0
    for i, _ in enumerate(t):
        p = p0 * (m / m0) ** POLY_N
        md, pin = flow(p, nozzle_area)
        out["p_tank"][i], out["p_in"][i], out["mdot"][i] = p, pin, md
        m -= md * dt
    out["t"] = t
    return out


def dh(p_in):
    return CP * T_AIR * (1 - (P_AMB / p_in) ** ((GAMMA - 1) / GAMMA)) if p_in > P_AMB else 0.0


if __name__ == "__main__":
    for A in (6e-6, 8e-6, 10e-6, 12e-6, 14e-6, 18e-6, 24e-6):
        b = blowdown(nozzle_area=A, dt=0.5)
        P = b["mdot"] * np.array([dh(p) for p in b["p_in"]])
        print(f"nozzle {A*1e6:.0f} mm2: t0 mdot {b['mdot'][0]*1e3:.1f} g/s inlet {(b['p_in'][0]-P_AMB)/PSI:.0f} psig "
              f"P_isen {P[0]:.0f} W, 30s E_isen {np.trapezoid(P, b['t'])/1e3:.1f} kJ, tank end {(b['p_tank'][-1]-P_AMB)/PSI:.0f} psig")
