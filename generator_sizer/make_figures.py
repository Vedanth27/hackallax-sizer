"""Regenerate every electrical figure + results.json.  Usage: python3 make_figures.py
Edit model.py (ASSUMED values) or add turbine_curve.csv, then re-run, then
python3 build_page.py to rebuild overview.html."""
import json, os, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model as M

OUT = os.path.join(M.HERE, "figs"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "svg.fonttype": "path", "figure.dpi": 100})
ASSUMED = "Turbine curve ASSUMED (25% of isentropic air power at best speed) until measured"
IS_MEASURED = os.path.exists(M.TURBINE_CSV)
if IS_MEASURED:
    ASSUMED = "Turbine curve from measured turbine_curve.csv"


def save(fig, name):
    fig.text(0.01, 0.005, ASSUMED, fontsize=8, color=INK2, ha="left", va="bottom")
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


R = {}
turb = M.default_turbine()
sim = M.simulate(turb=turb)
E = M.energies(sim)
R["base"] = dict(energy_kJ=sim["energy"] / 1e3, peak_1s_W=sim["peak_1s"],
                 rpm0=sim["rpm"][0], rpm30=sim["rpm"][-1], V0=sim["V"][0], I0=sim["I"][0],
                 V30=sim["V"][-1], I30=sim["I"][-1], p_end=sim["p_tank_psig"][-1],
                 shaft_kJ=E["P_shaft"] / 1e3, energies_J=E, RL=M.RL)

# ---------- 1. V, I, P over the blowdown (small multiples, one axis each) -----
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), sharex=True)
t = sim["t"]
for a, key, col, unit, title, lim in [
        (ax[0], "V", BLUE, "V", "Load voltage", M.V_RATED),
        (ax[1], "I", ORANGE, "A", "Current", M.I_RATED),
        (ax[2], "P_load", AQUA, "W", "Power into load  P = V²/R", None)]:
    a.plot(t, sim[key], color=col)
    a.set_title(title); a.set_xlabel("time into run, s"); a.set_ylabel(unit)
    a.set_xlim(0, 30); a.set_ylim(0, (lim or max(sim[key])) * 1.12)
    if lim:
        a.axhline(lim, color=INK2, lw=1, ls=(0, (4, 3)))
        a.text(29.5, lim, f"rating {lim:.0f} {unit}", ha="right", va="bottom", fontsize=9, color=INK2)
    a.annotate(f"{sim[key][0]:.0f}" if key != "I" else f"{sim[key][0]:.1f}",
               (0, sim[key][0]), xytext=(6, -14 if key == "I" else 4), textcoords="offset points", fontsize=9.5, color=INK)
    a.annotate(f"{sim[key][-1]:.0f}" if key != "I" else f"{sim[key][-1]:.1f}",
               (30, sim[key][-1]), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=9.5, color=INK)
ax[2].fill_between(t, sim["P_load"], color=AQUA, alpha=0.15, lw=0)
ax[2].text(15, max(sim["P_load"]) * 0.18, f"{sim['energy']/1e3:.1f} kJ", ha="center", fontsize=12, color=INK, weight="bold")
fig.tight_layout(); save(fig, "06_blowdown_VIP")

# ---------- 2. energy flow: where the air's energy goes (30 s) ---------------
steps = [("Air energy through the hose (isentropic, at tank pressure)", E["P_isen_tank"], None),
         ("Lost in hose and quick-disconnects", -(E["P_isen_tank"] - E["P_isen"]), "air"),
         ("Lost in nozzle and turbine", -(E["P_isen"] - E["P_shaft"]), "air"),
         ("Lost in gearbox", -E["P_gb"], "mech"),
         ("Generator no-load drag (bearings, brushes, iron)", -E["P_nl"], "elec"),
         ("Generator brush voltage drop", -E["P_brush"], "elec"),
         ("Generator copper (I²·Rw)", -E["P_cu"], "elec"),
         ("Delivered to the 12 Ω load  (scored)", E["P_load"], None)]
fig, a = plt.subplots(figsize=(11, 4.2))
run = 0; ys = range(len(steps))[::-1]
for y, (lab, v, kind) in zip(ys, steps):
    if kind is None:
        a.barh(y, v / 1e3, color=BLUE if run == 0 else AQUA, height=0.62); run = v if run == 0 else run
        a.text(v / 1e3 + 0.8, y, f"{v/1e3:.1f} kJ", va="center", fontsize=10, color=INK, weight="bold")
    else:
        c = {"air": "#b9b9b9", "mech": YELLOW, "elec": ORANGE}[kind]
        a.barh(y, v / 1e3, left=run / 1e3, color=c, height=0.62)
        a.text(run / 1e3 + 0.8, y, f"−{-v/1e3:.1f} kJ", va="center", fontsize=10, color=INK)
        run += v
a.set_yticks(list(ys)); a.set_yticklabels([s[0] for s in steps], color=INK)
a.set_xlabel("energy over the 30 s run, kJ"); a.grid(axis="y", visible=False)
a.set_title("Where the air's energy goes in 30 s")
gen_eff = E["P_load"] / (E["P_load"] + E["P_cu"] + E["P_brush"] + E["P_nl"])
chain = E["P_load"] / E["P_shaft"]
a.text(0.99, 0.04, f"Electrical side keeps {gen_eff*100:.0f}% of generator shaft power,\n"
       f"{chain*100:.0f}% of turbine shaft power (incl. gearbox)", transform=a.transAxes,
       ha="right", va="bottom", fontsize=10, color=INK)
fig.tight_layout(); save(fig, "02_energy_flow")
R["chain"] = dict(gen_eff=gen_eff, shaft_to_load=chain)

# ---------- 3. torque-speed: turbine curves x generator load line ------------
fig, a = plt.subplots(figsize=(7.5, 4.6))
TS0, WF0 = turb.curve(M.air_state(0)) if hasattr(turb, "curve") else (M.T_MAX_GEN, M.rad(3000))
XMAX = round(M.rpm(WF0) * 1.2, -2); YMAX = max(TS0 * 1.12, M.T_MAX_GEN * 1.3)
w = np.linspace(0, M.rad(XMAX), 300); r = M.rpm(w)
for ti, col in [(0, BLUE), (10, AQUA), (20, YELLOW), (30, ORANGE)]:
    s = M.air_state(ti)
    tq = [turb.torque(x, s) for x in w]
    a.plot(r, tq, color=col, lw=1.8)
    wo = M.operating_point(turb, s, M.RL)
    a.plot(M.rpm(wo), M.gen_torque(wo, M.RL), "o", ms=8, color=col, mec="white", mew=2, zorder=5)
    psig = (s["p_tank"] - M.P_AMB) / M.PSI
    k = 2
    a.text(r[k] + 15, tq[k] + 0.3, f"{ti} s · tank {psig:.0f} psig", fontsize=9, color=INK,
           bbox=dict(fc="white", ec="none", pad=1.2), zorder=4)
for rl, ls, lab in [(M.RL, "-", f"Generator + {M.RL:.0f} Ω load"), (6, (0, (2, 2)), "6 Ω"), (33, (0, (5, 3)), "33 Ω")]:
    a.plot(r, [M.gen_torque(x, rl) for x in w], color=INK, lw=2 if rl == M.RL else 1.1, ls=ls)
    xi = {M.RL: 0.8, 6: None, 33: 0.9}[rl]
    xi = XMAX * xi if xi else min(XMAX * 0.75, (YMAX * 0.55 - M.T_NL) / (M.KT * M.KE / (M.RW + 6)) * 60 / (2 * np.pi))
    a.text(xi, M.gen_torque(M.rad(xi), rl) + YMAX * (0.05 if rl == M.RL else 0.02), lab, fontsize=9.5, color=INK,
           ha="right" if rl == M.RL else "center", bbox=dict(fc="white", ec="none", pad=1.2), zorder=4)
a.axhspan(M.T_MAX_GEN, YMAX, color=RED, alpha=0.07, lw=0)
a.axhline(M.T_MAX_GEN, color=RED, lw=1.4, ls=(0, (6, 3)))
a.text(XMAX * 0.99, M.T_MAX_GEN + YMAX * 0.015, f"{M.T_MAX_GEN:.0f} N·m structural limit at generator input", ha="right", fontsize=9.5, color=INK,
       bbox=dict(fc="white", ec="none", pad=1.2))
a.set_xlim(0, XMAX); a.set_ylim(0, YMAX)
a.set_xlabel("generator speed, rpm"); a.set_ylabel("torque at generator shaft, N·m")
a.set_title("Operating point = turbine torque meets generator load line")
fig.tight_layout(); save(fig, "03_torque_speed")

# ---------- 4. energy vs load resistance (gear re-optimised each R) ----------
def bank_values():
    tens = {0: "", 10: "4×10 2s2p", 5: "2×10 par", 2.5: "4×10 par", 20: "2×10 ser", 40: "4×10 ser", 3.33: "3×10 par"}
    th = {0: "", 16.5: "2×33 par", 33: "1×33", 66: "2×33 ser"}
    vals = set()
    for (a1, _), (b1, _), k in itertools.product(tens.items(), th.items(), range(7)):
        v = a1 + b1 + k
        if 0 < v <= 70: vals.add(round(v, 2))
    return sorted(vals)
Rs = [3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 33, 45, 66]
ens = []
for rl in Rs:
    wf, e = M.optimise_gear(rl, lo=300, hi=4000, step=50, dt=0.5)
    ens.append(e / 1e3)
best = max(ens)
fig, a = plt.subplots(figsize=(7.5, 4.0))
a.axhspan(best * 0.98, best * 1.001, color=BLUE, alpha=0.08, lw=0)
a.text(68, best * 0.982, "within 2% of best", ha="right", va="top", fontsize=9, color=INK2)
a.plot(Rs, ens, color=BLUE, marker="o", ms=5, mec="white", mew=1.5)
e12 = ens[Rs.index(12)]
a.plot([12], [e12], "o", ms=10, color=AQUA, mec="white", mew=2, zorder=6)
a.annotate(f"12 Ω chosen: {e12:.1f} kJ", (12, e12), xytext=(16, best - (best - min(ens)) * 0.45), fontsize=10, color=INK,
           arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
a.text(3.0, min(ens) * 0.915, "12 Ω is built exactly from the bank: 4×10 Ω as 2s2p (=10 Ω) + 2×1 Ω in series",
       ha="left", va="bottom", fontsize=9, color=INK2)
a.set_xscale("log"); a.set_xticks([3, 5, 10, 12, 20, 33, 66]); a.set_xticklabels(["3", "5", "10", "12", "20", "33", "66"])
a.minorticks_off(); a.set_xlim(2.8, 72); a.set_ylim(min(ens) * 0.9, best * 1.04)
a.set_xlabel("load resistance, Ω (log scale; gear ratio re-optimised for each)"); a.set_ylabel("30 s energy, kJ")
a.set_title("Energy vs load: a flat optimum, 12 Ω is on it")
fig.tight_layout(); save(fig, "04_energy_vs_load")
R["energy_vs_R"] = dict(R=Rs, kJ=ens)

# ---------- 5. gear ratio: energy vs start rpm (12 ohm) ----------------------
wf_b = int(M.WF0_GEN_RPM); wfs = list(range(int(wf_b * 0.5), int(wf_b * 2.5), max(25, wf_b // 30))); starts = []; eg = []; pk = []
for wf in wfs:
    s = M.simulate(turb=M.LinearTurbine(wf0_gen_rpm=wf), dt=0.25)
    eg.append(s["energy"] / 1e3); pk.append(s["peak_1s"]); starts.append(wf)
fig, a = plt.subplots(figsize=(7.5, 3.8))
a.plot(starts, eg, color=BLUE)
ib = int(np.argmax(eg)); a.plot(starts[ib], eg[ib], "o", ms=9, color=AQUA, mec="white", mew=2)
a.annotate(f"best: turbine free speed = {starts[ib]:,} rpm\nat the generator, i.e. gear ratio =\nturbine free rpm ÷ {starts[ib]:,}",
           (starts[ib], eg[ib]), xytext=(starts[ib] * 1.35, eg[ib] - (max(eg) - min(eg)) * 0.2), fontsize=9.5, color=INK,
           arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
a.set_xlabel("turbine free (no-load) speed seen at generator shaft, rpm  (set by gear ratio)")
a.set_ylabel("30 s energy, kJ"); a.set_title("Gear ratio sets how well the turbine is loaded")
fig.tight_layout(); save(fig, "05_gear_ratio")
R["gear"] = dict(best_wf0=starts[ib], best_kJ=eg[ib])

# ---------- 6. loss balance vs generator rpm --------------------------------
fig, a = plt.subplots(figsize=(7.5, 4.2))
RP0 = float(sim["rpm"][0]); RPX = round(RP0 * 3, -2); RPN = round(RP0 * 0.2, -1)
rp = np.linspace(RPN, RPX, 300); wv = M.rad(rp)
P_out = sim["P_load"][0]  # deliver the start-of-run electrical power
I = np.array([P_out / (M.KE * x) for x in wv])  # approx current for that power
cu = I ** 2 * M.RW; br = I * M.V_BRUSH; nl = M.T_NL * wv; tot = cu + br + nl
a.plot(rp, cu, color=ORANGE, label="copper  I²·Rw  (falls with speed)")
a.plot(rp, nl, color=VIOLET, label="no-load drag  T₀·ω  (rises with speed)")
a.plot(rp, br, color=YELLOW, label="brush drop  2 V·I")
a.plot(rp, tot, color=INK, lw=2.4, label="total generator loss")
ib = int(np.argmin(tot))
a.plot(rp[ib], tot[ib], "o", ms=9, color=AQUA, mec="white", mew=2, zorder=6)
YL = float(min(tot.max(), tot.min() * 5))
a.annotate(f"minimum ≈ {rp[ib]:,.0f} rpm", (rp[ib], tot[ib]), xytext=(rp[ib] * 1.15, tot[ib] + YL * 0.25), fontsize=10,
           color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
rpm_v = M.V_RATED / M.KE_V_PER_RPM
if rpm_v < RPX:
    a.axvspan(rpm_v, RPX, color="#999999", alpha=0.12, lw=0)
    a.text(rpm_v + RPX * 0.01, YL * 0.95, f"over {M.V_RATED:.0f} V rating", fontsize=9, color=INK2)
rpm_i = P_out / (M.KE * M.I_RATED) * 60 / (2 * np.pi)
if rpm_i > RPN:
    a.axvspan(RPN, rpm_i, color="#999999", alpha=0.12, lw=0)
    a.text(RPN + RPX * 0.01, YL * 0.95, f"over {M.I_RATED:.0f} A rating", fontsize=9, color=INK2)
a.set_xlim(RPN, RPX); a.set_ylim(0, YL)
a.set_xlabel("generator speed, rpm"); a.set_ylabel("loss, W")
a.set_title(f"Generator losses while delivering {P_out:,.0f} W (run start)")
a.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92))
fig.tight_layout(); save(fig, "05b_loss_vs_rpm")
R["loss_opt_rpm"] = float(rp[ib]); R["loss_P_out"] = float(P_out)

# ---------- 6b. startup torque at the generator coupling --------------------
fig, a = plt.subplots(figsize=(7.5, 4.2))
jr = np.logspace(-4, -1, 200)
st = {}
for eta, col in [(0.15, AQUA), (0.25, BLUE), (0.35, ORANGE)]:
    ts, _ = M.LinearTurbine(eta=eta).curve(M.air_state(0))
    tc = [M.startup_coupling_torque(ts, j) for j in jr]
    a.plot(jr, tc, color=col, label=f"turbine {eta*100:.0f}%" + ("  (base)" if eta == 0.25 else ""))
    jneed = max(0.0, M.J_GEN * ((ts - M.T_NL) / (M.T_MAX_GEN - M.T_NL) - 1))
    st[eta] = dict(stall=ts, j_needed=jneed)
    if jneed > 0:
        a.plot(jneed, M.T_MAX_GEN, "o", ms=8, color=col, mec="white", mew=2, zorder=6)
a.axhspan(M.T_MAX_GEN, 100, color=RED, alpha=0.07, lw=0)
a.axhline(M.T_MAX_GEN, color=RED, lw=1.4, ls=(0, (6, 3)))
a.text(1.05e-4, M.T_MAX_GEN + 0.4, f"{M.T_MAX_GEN:.0f} N·m limit", fontsize=9.5, color=INK)
op = max(M.gen_torque(M.rad(r), M.RL) for r in sim["rpm"])
a.axhline(op, color=INK2, lw=1, ls=(0, (2, 2)))
a.text(1.05e-4, op + 0.4, f"steady running, base case: {op:.1f} N·m", fontsize=9, color=INK2)
a.axvline(M.J_GEN, color=INK2, lw=1)
YS = max(st[e]['stall'] for e in st) * 1.1
a.text(M.J_GEN * 1.08, 0.3, "= generator rotor inertia", fontsize=9, color=INK2, va="bottom")
a.set_xscale("log"); a.set_xlim(1e-4, 1e-1); a.set_ylim(0, max(YS, M.T_MAX_GEN * 1.3))
a.set_xlabel("turbine + gearbox inertia seen at generator shaft, kg·m²  (= J_turbine × ratio²)")
a.set_ylabel("peak coupling torque, N·m")
a.set_title("Start-up: air hits a stopped rotor")
a.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.8))
fig.tight_layout(); save(fig, "07_startup_torque")
R["torque"] = dict(limit=M.T_MAX_GEN, op_max=op, J_gen=M.J_GEN,
                   cases={str(k): v for k, v in st.items()})

# ---------- 7. sensitivity to turbine efficiency ----------------------------
sens = []
for eta in (0.15, 0.25, 0.35):
    tb = M.LinearTurbine(eta=eta)
    s = M.simulate(turb=tb)
    sens.append(dict(eta=eta, kJ=s["energy"] / 1e3, peak=s["peak_1s"], Vmax=float(max(s["V"])),
                     Tmax=float(max(M.gen_torque(M.rad(r), M.RL) for r in s["rpm"])),
                     Tstall=float(tb.curve(M.air_state(0))[0]),
                     Imax=float(max(s["I"])), rpm0=float(s["rpm"][0])))
R["sensitivity"] = sens
# torque vs load value (steady, run start) and gear needed for stall <= limit
R["torque_vs_R"] = {str(r): M.gen_torque(M.operating_point(turb, M.air_state(0), r), r) for r in (1, 2, 2.5, 3, 4, 6, 12)}
for wf in range(300, 8000, 25):
    tb = M.LinearTurbine(eta=0.35, wf0_gen_rpm=wf)
    if tb.curve(M.air_state(0))[0] <= M.T_MAX_GEN:
        R["gear_for_limit"] = dict(wf0=wf, kJ=M.simulate(turb=M.LinearTurbine(wf0_gen_rpm=wf), dt=0.25)["energy"] / 1e3); break
# torque vs load crossing, short circuit
rs = np.linspace(0.5, 12, 200)
tq = [M.gen_torque(M.operating_point(turb, M.air_state(0), r), r) for r in rs]
over = [r for r, x in zip(rs, tq) if x > M.T_MAX_GEN]
R["R_below_limit"] = float(max(over)) if over else 0.0
E0 = M.KE * M.rad(sim["rpm"][0])
R["short"] = dict(I=(E0 - M.V_BRUSH) / M.RW, T=M.KT * (E0 - M.V_BRUSH) / M.RW)

# ideal tracking load (MPPT) vs fixed 12 ohm, same gear
def best_P(ti):
    a_ = M.air_state(ti); best = 0
    for r in np.linspace(2, 60, 60):
        wo = M.operating_point(turb, a_, r); i_ = M.gen_current(wo, r); best = max(best, i_ * i_ * r)
    return best
tt = np.arange(0, 30.01, 1.0)
R["mppt_gain"] = float(np.trapezoid([best_P(x) for x in tt], tt) / np.trapezoid(np.interp(tt, sim["t"], sim["P_load"]), tt) - 1)

# ---------- 8. air side: nozzle area vs available air energy, two hoses ------
import air as AIR
fig, a = plt.subplots(figsize=(7.5, 3.8))
areas = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 22, 26]) * 1e-6
hose_save = AIR.HOSE_ID; R["nozzle"] = {}
for hid, col, lab in [(0.25 * 0.0254, BLUE, '1/4" ID hose (assumed)'), (0.375 * 0.0254, ORANGE, '3/8" ID hose')]:
    AIR.HOSE_ID = hid; ee = []
    for ar in areas:
        bd = AIR.blowdown(nozzle_area=ar, dt=0.5)
        ee.append(np.trapezoid(bd["mdot"] * np.array([AIR.dh(p) for p in bd["p_in"]]), bd["t"]) / 1e3)
    a.plot(areas * 1e6, ee, color=col, label=lab)
    ib = int(np.argmax(ee)); a.plot(areas[ib] * 1e6, ee[ib], "o", ms=8, color=col, mec="white", mew=2)
    R["nozzle"][lab] = dict(best_mm2=float(areas[ib] * 1e6), kJ=float(ee[ib]))
AIR.HOSE_ID = hose_save
a.axvline(AIR.NOZZLE_AREA * 1e6, color=INK2, lw=1, ls=(0, (2, 2)))
a.text(AIR.NOZZLE_AREA * 1e6 + 0.3, a.get_ylim()[0] + 1, f"model uses {AIR.NOZZLE_AREA*1e6:.0f} mm²", fontsize=9, color=INK2)
a.set_xlabel("turbine nozzle throat area (total, effective), mm²"); a.set_ylabel("30 s isentropic air energy, kJ")
a.set_title(f"Air available after the 25 ft hose, {AIR.P0_TANK_PSIG:.0f} psig start")
a.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout(); save(fig, "08_nozzle_air")

# 3/8 hose scenario through the whole chain
AIR.HOSE_ID = 0.375 * 0.0254; M._BD.clear()
s38 = M.simulate(turb=M.LinearTurbine())
R["hose38"] = dict(kJ=s38["energy"] / 1e3, peak=s38["peak_1s"], rpm0=float(s38["rpm"][0]), V0=float(s38["V"][0]), I0=float(s38["I"][0]))
AIR.HOSE_ID = hose_save; M._BD.clear()
R["air"] = dict(p0=AIR.P0_TANK_PSIG, hose_ft=AIR.HOSE_LEN / 0.3048, hose_in=AIR.HOSE_ID / 0.0254, nozzle=AIR.NOZZLE_AREA * 1e6,
                p_in0=(M.air_state(0)["p_in"] - M.P_AMB) / M.PSI, mdot0=M.air_state(0)["mdot"], P_isen0=M.air_state(0)["P_isen"])
json.dump(R, open(os.path.join(M.HERE, "results.json"), "w"), indent=1, default=float)
print(json.dumps({k: R[k] for k in ("gear", "loss_opt_rpm", "chain", "sensitivity")}, indent=1, default=float))
print("energy vs R", [round(x, 2) for x in ens])
