"""
Air-motor -> generator -> load-resistor model for the Hackallax air turbine.

Every number that depends on the turbine (not yet built/measured) is marked
ASSUMED. To use real data, drop a CSV of measured turbine torque into
TURBINE_CSV (see turbine_curve_template.csv) and re-run make_figures.py.

Model (quasi-steady, 0.1 s steps):
  tank   : 15 gal, isothermal blowdown, choked hose flow proportional to tank
           pressure (calibrated: 37 g/s at 200 psig, hose/QD ~12 mm^2).
  turbine: linear torque-speed line, T = Ts*(1 - w/wf). Peak shaft power
           = ETA_TURB * isentropic air power at the turbine inlet. Free speed
           scales with jet velocity (sqrt of the isentropic enthalpy drop).
  gearbox: fixed ratio, ETA_GB efficient.
  gen    : Baldor CDP3590 DC PM motor used as generator.
           E = Ke*w, I = (E - Vbrush)/(Rw + RL), T = Kt*I + T_noload.
  load   : fixed resistor RL, scored power P = I^2 * RL = V^2/RL.
"""
import csv, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- generator: Baldor CDP3590, 2 hp, 180 V (datasheet) ----------
KE_V_PER_RPM = 0.0715
KE = KE_V_PER_RPM * 60 / (2 * math.pi)  # V/(rad/s) == Kt in Nm/A (0.683)
KT = 0.682
RW = 0.494          # armature resistance, ohm
T_NL = 0.48         # no-load (friction + iron) torque, Nm
V_BRUSH = 2.0       # total brush drop, V (typical)
I_RATED = 10.0      # continuous A
J_GEN = 30.34 * 2.926e-4  # rotor inertia, kg m^2 (Baldor info packet: 30.34 lb-in^2)
T_MAX_GEN = 12.0    # structural limit at generator input shaft, N m (team)
V_RATED = 180.0

# ---------------- load ----------------------------------------------------------
RL = 12.0           # chosen: 4x10 ohm as 2s2p (=10) + 2x1 ohm in series

# ---------------- air supply: see air.py (tank, 25 ft hose, QD, nozzle) -------
import air as AIR
P_AMB, PSI = AIR.P_AMB, AIR.PSI
P0_TANK_PSIG = AIR.P0_TANK_PSIG
DURATION = 30.0
DT = 0.1

# ---------------- turbine (ASSUMED until measured) -----------------------------
ETA_TURB = 0.25     # ASSUMED: peak shaft power / isentropic air power
ETA_GB = 0.92       # ASSUMED gearbox efficiency
WF0_GEN_RPM = 1550.0  # ASSUMED turbine free speed at t=0, referred to the
                      # generator shaft (= turbine free rpm / gear ratio)
TURBINE_CSV = os.path.join(HERE, "turbine_curve.csv")  # optional real data
# If the CSV exists, GEAR_RATIO is used to refer turbine rpm to the generator.
GEAR_RATIO = 11.0   # ASSUMED: turbine rpm / generator rpm (only used with CSV)


def rpm(w):
    return w * 60 / (2 * math.pi)


def rad(r):
    return r * 2 * math.pi / 60


_BD = {}


def air_state(t, p0_psig=None):
    """Tank pressure, mass flow and isentropic air power at time t (from air.py)."""
    key = (AIR.P0_TANK_PSIG if p0_psig is None else p0_psig, AIR.NOZZLE_AREA, AIR.HOSE_ID, AIR.QD_AREA)
    if key not in _BD:
        _BD[key] = AIR.blowdown(duration=DURATION + 1, dt=0.05, p0_psig=key[0])
    b = _BD[key]
    p = float(np.interp(t, b["t"], b["p_tank"]))
    p_in = float(np.interp(t, b["t"], b["p_in"]))
    mdot = float(np.interp(t, b["t"], b["mdot"]))
    return dict(p_tank=p, p_in=p_in, mdot=mdot, dh=AIR.dh(p_in),
                P_isen=mdot * AIR.dh(p_in), P_isen_tank=mdot * AIR.dh(p))


def _dh0():
    return air_state(0)["dh"]


class LinearTurbine:
    """ASSUMED turbine: straight torque-speed line, referred to the generator
    shaft (after gearbox). wf0 = free speed at t=0 on the generator shaft."""

    def __init__(self, eta=ETA_TURB, wf0_gen_rpm=None):
        self.eta = eta
        # wf0 is set by the gear ratio. Default: the energy-optimal value for a
        # 12 ohm load (found by optimise_gear; re-run it when air data changes).
        self.wf0 = rad(wf0_gen_rpm if wf0_gen_rpm else WF0_GEN_RPM)

    def curve(self, a):
        """Return (Ts, wf) on the generator shaft for air state a."""
        pmax = self.eta * a["P_isen"]
        wf = self.wf0 * math.sqrt(a["dh"] / _dh0())
        ts = 4 * pmax / wf  # peak of Ts*w*(1-w/wf) is Ts*wf/4
        return ts * ETA_GB, wf

    def torque(self, w, a):
        ts, wf = self.curve(a)
        return max(0.0, ts * (1 - w / wf))

    def shaft_power_turbine(self, w, a):
        ts, wf = self.curve(a)
        return max(0.0, ts * (1 - w / wf)) * w / ETA_GB


class CsvTurbine:
    """Measured turbine. CSV columns: inlet_psig, turbine_rpm, torque_Nm.
    Torque is interpolated in rpm, then linearly in inlet pressure."""

    def __init__(self, path, gear=GEAR_RATIO):
        rows = list(csv.DictReader(open(path)))
        self.gear = gear
        self.tables = {}
        for r in rows:
            self.tables.setdefault(float(r["inlet_psig"]), []).append(
                (float(r["turbine_rpm"]), float(r["torque_Nm"])))
        for k in self.tables:
            self.tables[k].sort()
        self.ps = sorted(self.tables)

    def _tq(self, p_psig, trpm):
        def at(pk):
            xs, ys = zip(*self.tables[pk])
            return float(np.interp(trpm, xs, ys, right=0.0))
        ps = self.ps
        if p_psig <= ps[0]:
            return at(ps[0]) * p_psig / ps[0] if ps[0] > 0 else 0.0
        if p_psig >= ps[-1]:
            return at(ps[-1])
        i = np.searchsorted(ps, p_psig)
        f = (p_psig - ps[i - 1]) / (ps[i] - ps[i - 1])
        return (1 - f) * at(ps[i - 1]) + f * at(ps[i])

    def torque(self, w, a):
        p_psig = (a["p_in"] - P_AMB) / PSI
        return max(0.0, self._tq(p_psig, rpm(w) * self.gear) * self.gear * ETA_GB)

    def shaft_power_turbine(self, w, a):
        return self.torque(w, a) * w / ETA_GB


def default_turbine():
    if os.path.exists(TURBINE_CSV):
        return CsvTurbine(TURBINE_CSV)
    return LinearTurbine()


def gen_current(w, rl):
    return max(0.0, (KE * w - V_BRUSH) / (RW + rl))


def gen_torque(w, rl):
    return KT * gen_current(w, rl) + T_NL


def operating_point(turb, a, rl):
    """Speed where turbine torque (gen shaft) equals generator torque."""
    lo, hi = 0.0, rad(20000)
    f = lambda w: turb.torque(w, a) - gen_torque(w, rl)
    if f(1e-6) <= 0:
        return 0.0
    if f(hi) > 0:
        return hi
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if f(m) > 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def simulate(rl=RL, turb=None, duration=DURATION, dt=DT, p0_psig=None):
    turb = turb or default_turbine()
    t = np.arange(0, duration + 1e-9, dt)
    keys = "rpm V I P_load P_shaft P_gen_in P_cu P_brush P_nl P_gb P_isen P_isen_tank p_tank_psig".split()
    out = {k: np.zeros_like(t) for k in keys}
    for i, ti in enumerate(t):
        a = air_state(ti, p0_psig)
        w = operating_point(turb, a, rl)
        I = gen_current(w, rl)
        out["rpm"][i] = rpm(w)
        out["I"][i] = I
        out["V"][i] = I * rl
        out["P_load"][i] = I * I * rl
        out["P_cu"][i] = I * I * RW
        out["P_brush"][i] = I * V_BRUSH
        out["P_nl"][i] = T_NL * w if w > 0 else 0
        out["P_gen_in"][i] = gen_torque(w, rl) * w if w > 0 else 0
        out["P_shaft"][i] = turb.shaft_power_turbine(w, a)
        out["P_gb"][i] = out["P_shaft"][i] - out["P_gen_in"][i]
        out["P_isen"][i] = a["P_isen"]
        out["P_isen_tank"][i] = a["P_isen_tank"]
        out["p_tank_psig"][i] = (a["p_tank"] - P_AMB) / PSI
    out["t"] = t
    w1 = int(round(1.0 / dt))
    pl = out["P_load"]
    out["energy"] = float(np.trapezoid(pl, t))
    out["peak_1s"] = float(max(np.mean(pl[i:i + w1]) for i in range(len(pl) - w1)))
    return out


def optimise_gear(rl, eta=ETA_TURB, lo=1200, hi=9000, step=100, dt=0.25):
    """Best free speed (gen-shaft rpm) for load rl, i.e. the best gear ratio."""
    best = max((simulate(rl=rl, turb=LinearTurbine(eta, wf), dt=dt)["energy"], wf)
               for wf in range(lo, hi, step))
    return best[1], best[0]


def startup_coupling_torque(ts, j_turb_ref, j_gen=J_GEN):
    """Peak torque through the generator coupling when full air hits a stopped
    rotor (worst case: pressure rises instantly). Rigid shaft: the turbine's
    excess torque splits by inertia, so T_c = T_nl + J_g/(J_g+J_t')*(Ts - T_nl).
    j_turb_ref = turbine + gearbox inertia referred to the generator shaft
    (= J_turbine * gear_ratio^2). Peak is at zero speed."""
    return T_NL + j_gen / (j_gen + j_turb_ref) * (ts - T_NL)


def energies(sim):
    t = sim["t"]
    E = lambda k: float(np.trapezoid(sim[k], t))
    return {k: E(k) for k in "P_isen_tank P_isen P_shaft P_gb P_nl P_brush P_cu P_load".split()}


if __name__ == "__main__":
    s = simulate()
    print(f"energy {s['energy']/1e3:.2f} kJ, peak1s {s['peak_1s']:.0f} W, "
          f"start {s['rpm'][0]:.0f} rpm {s['V'][0]:.0f} V {s['I'][0]:.1f} A, "
          f"end {s['rpm'][-1]:.0f} rpm, tank end {s['p_tank_psig'][-1]:.0f} psig")
    for k, v in energies(s).items():
        print(k, round(v))
