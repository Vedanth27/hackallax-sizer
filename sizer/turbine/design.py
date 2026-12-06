"""Design-point sizing with RocketTurbines Turbine1D.

Turbine1D is an inverse-design code: you give it the shaft power and it returns
the exit pressure. We want exit static pressure = ambient, so we root-find on
shaft power. Blade speed is fixed by rpm and mean diameter, so the work
coefficient follows as psi = (P/mdot)/u^2.

Gas: RocketTurbines uses a calorically perfect gas. We set its Cp so that its
isentropic enthalpy drop from the design inlet state to ambient equals the
REAL-gas value from the fluids stage (CoolProp), so available energy is exact
at the design point.
"""
from __future__ import annotations

import copy
import math
import time
import warnings
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq  # used by matched_gas

from sizer.config import MM, UM
from sizer.fluids.blowdown import nozzle_throat_diameter
from sizer.interfaces import FluidsTrace, TurbineDesign

AIR_SPECIES = (("Nitrogen", "Oxygen", "Argon"), (0.7553, 0.2314, 0.0133), ("N2", "O2", "Ar"))


@lru_cache(maxsize=2)
def _base_gas():
    from RocketTurbines.IdealGas import IdealGas
    species, fractions, cea = AIR_SPECIES
    return IdealGas(T_max=320.0, T_min=100.0, species=list(species), mass_fractions=list(fractions),
                    cea_species=list(cea), P_max=2e6, P_min=1e5)


def matched_gas(p_t0: float, T_t0: float, p_exit: float, dh_is: float):
    """RocketTurbines gas with Cp chosen so cp*T0*(1-PR^(R/cp)) == real-gas dh_is."""
    gas = copy.copy(_base_gas())
    R = gas.R
    pr = p_exit / p_t0
    cp = brentq(lambda c: c * T_t0 * (1 - pr ** (R / c)) - dh_is, 1.2 * R, 20 * R)
    gas.Cp, gas.Cv = cp, cp - R
    gas.gamma = cp / (cp - R)
    return gas


@lru_cache(maxsize=8)
def _loss_model(rotor_type: str, extrapolation: str, nozzle_velocity_coefficient: float | None = None):
    """Traupel loss model. With nozzle_velocity_coefficient set, the stator (nozzle) loss is
    zeta = 1 - phi^2 instead of Traupel's vane-cascade correlation. That correlation treats each
    discrete slot/hole nozzle as a cascade vane of chord = chord/pitch x nozzle spacing (~33 mm,
    5 mm tall -> huge secondary loss), which is not the short nozzle that is actually built."""
    from RocketTurbines.TraupelLossModel import TraupelLossModel
    if nozzle_velocity_coefficient is None:
        return TraupelLossModel(extrapolation_method=extrapolation, rotor=rotor_type)
    zeta_n = 1.0 - float(nozzle_velocity_coefficient) ** 2

    class _NozzleCoefficientLossModel(TraupelLossModel):
        def calculate_blade_row_aerodynamic_loss(self, blade_row, *args, **kwargs):
            if blade_row != "stator":
                return super().calculate_blade_row_aerodynamic_loss(blade_row, *args, **kwargs)
            keys = ("zeta_p0", "corrected_zeta_p0", "zeta_h", "zeta_C", "zeta_f", "zeta_a",
                    "zeta_short_blade", "zeta_rest")
            breakdown = {k: 0.0 for k in keys}
            breakdown.update(zeta_p=zeta_n, integrated_zeta_p=zeta_n)
            return zeta_n, breakdown

    return _NozzleCoefficientLossModel(extrapolation_method=extrapolation, rotor=rotor_type)


# Traupel's roughness chart (chi_R, Fig. 8.4.6) ends at k_s/chord = 2e-3; beyond it the loss
# model holds the last value (extrapolation: closest), i.e. rougher blades are NOT penalised further.
TRAUPEL_MAX_KS_OVER_CHORD = 2e-3


def flow_coefficient(tc: dict, gas, mdot: float, T_t0: float, dh_is: float, p_exit: float, u: float,
                     D: float) -> float:
    """Rotor-exit flow coefficient phi = v_ax/u.

    Either given directly (turbine.flow_coefficient) or, if that is null, derived from the
    target blade height ratio turbine.blade_height_over_diameter (h/D) by continuity:
        mdot = rho2 * phi*u * admission * pi*D*h
    rho2 is estimated at ambient pressure with a typical 45% efficient expansion; the true
    blade height comes out of RocketTurbines and is reported in the geometry.
    """
    if tc.get("flow_coefficient") is not None:
        return float(tc["flow_coefficient"])
    h = float(tc["blade_height_over_diameter"]) * D
    T2 = T_t0 - 0.45 * dh_is / gas.Cp
    rho2 = p_exit / (gas.R * T2)
    phi = mdot / (rho2 * u * float(tc["admission_fraction"]) * math.pi * D * h)
    return float(np.clip(phi, 0.05, 3.0))


def converging_nozzle(p_t0: float, T_t0: float, p_amb: float, gas_model: str, gas_name: str) -> dict:
    """Choked converging (no diverging section) nozzle, real gas.

    The throat is found where the mass flux rho*v peaks along the isentrope (exact choking for a
    real gas). If the throat pressure p* is above ambient the jet is under-expanded and finishes
    expanding outside the nozzle; its useful (momentum-equivalent) velocity is
        v_eff = v* + (p* - p_amb) / (rho* v*)
    which is below the ideal fully-expanded velocity. We return the EQUIVALENT inlet total pressure
    p_t0_eff whose isentropic expansion to ambient gives exactly v_eff, so the meanline (which always
    expands to ambient) sees the converging nozzle's jet. The lost energy shows up in eta.
    """
    from scipy.optimize import brentq, minimize_scalar
    from sizer.fluids.gas import isentropic_enthalpy_drop
    dh_full = float(isentropic_enthalpy_drop(p_t0, T_t0, p_amb, gas_model, gas_name))
    if gas_model == "perfect":
        from sizer.fluids.gas import GASES
        R, g = GASES[gas_name]
        cp = g * R / (g - 1)

        def flux(p):
            T = T_t0 * (p / p_t0) ** ((g - 1) / g)
            v = math.sqrt(max(2 * cp * (T_t0 - T), 0.0))
            return p / (R * T) * v, v
    else:
        import CoolProp
        from sizer.fluids.gas import COOLPROP_NAMES, _state
        st = _state(COOLPROP_NAMES[gas_name])
        st.update(CoolProp.PT_INPUTS, p_t0, T_t0)
        h0, s0 = st.hmass(), st.smass()

        def flux(p):
            st.update(CoolProp.PSmass_INPUTS, p, s0)
            v = math.sqrt(max(2 * (h0 - st.hmass()), 0.0))
            return st.rhomass() * v, v
    res = minimize_scalar(lambda p: -flux(p)[0], bounds=(0.35 * p_t0, 0.75 * p_t0), method="bounded",
                          options={"xatol": 1e-5 * p_t0})
    p_star = float(res.x)
    G_star, v_star = flux(p_star)
    if p_star <= p_amb:                  # not choked: behaves like a fully expanded nozzle
        return dict(p_t0_eff=p_t0, dh_eff=dh_full, p_star=p_amb, v_star=math.sqrt(2 * dh_full),
                    v_eff=math.sqrt(2 * dh_full), v_full=math.sqrt(2 * dh_full), underexpansion_loss=0.0)
    v_eff = v_star + (p_star - p_amb) / G_star
    dh_eff = 0.5 * v_eff**2
    p_eff = brentq(lambda p: float(isentropic_enthalpy_drop(p, T_t0, p_amb, gas_model, gas_name)) - dh_eff,
                   p_amb * (1 + 1e-6), p_t0, xtol=1.0)
    return dict(p_t0_eff=p_eff, dh_eff=dh_eff, p_star=p_star, v_star=v_star, v_eff=v_eff,
                v_full=math.sqrt(2 * dh_full), underexpansion_loss=1 - dh_eff / dh_full)


def nozzle_area_ratio(mach: float, gamma: float) -> float:
    g, M = gamma, max(mach, 1.0)
    return (1 / M) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * M**2)) ** ((g + 1) / (2 * (g - 1)))


def nozzle_geometry(cfg: dict, A_total: float, h_stator: float, eps: float, alpha1: float,
                    pitch: float) -> dict:
    """C-D nozzle dimensions consistent with the meanline stator.

    slot  (default): rectangular C-D passages of height = stator blade height, i.e. exactly the
                     cascade RocketTurbines analyses. throat width = A_total / (n * h).
    round:           drilled conical C-D holes, d = sqrt(4 A / (pi n)). The meanline assumes the
                     jet fills the blade height, so round holes need blade height ~ hole size.
    """
    n = int(cfg["turbine"]["nozzle_count"])
    shape = str(cfg["turbine"]["blades"].get("nozzle_shape", "slot")).lower()
    if shape == "slot":
        w_t, h_t = A_total / (n * h_stator), h_stator
        w_e, h_e = eps * w_t, h_stator
    elif shape == "round":
        w_t = h_t = math.sqrt(4 * A_total / (math.pi * n))
        w_e = h_e = w_t * math.sqrt(eps)
    else:
        raise ValueError(f"turbine.blades.nozzle_shape must be slot or round, got '{shape}'")
    return dict(nozzle_shape=shape, nozzle_area_ratio=eps, nozzle_throat_width=w_t, nozzle_throat_height=h_t,
                nozzle_exit_width=w_e, nozzle_exit_height=h_e, nozzle_throat_min_dim=min(w_t, h_t),
                nozzle_footprint=w_e / max(math.cos(alpha1), 1e-3), nozzle_pitch=pitch)


H_SHROUD_OVER_L = 0.008   # RocketTurbines default blade/casing overlap ratio (kept)


def _shroud_args(bl: dict, h_est: float) -> dict:
    """turbine.blades.shroud -> RocketTurbines shrouded-rotor inputs (tip ring + half-labyrinth seal).

    RocketTurbines sets the shroud-to-casing axial gap as s_ax_shroud = 2 * 0.008 * blade height
    (~0.02 mm for a 1 mm blade), which makes the shroud gap loss zeta_a = 0.04/sin(beta2) * s_ax/l
    almost free. The real printed gap (shroud.axial_gap_mm, >= 0.6 mm) is imposed here through the
    ratio, using the target blade height h_est = (h/D) * D (within a few % of the sized height)."""
    sh = bl.get("shroud") or {}
    if not sh.get("enabled", False):
        return {}
    gap = float(sh.get("axial_gap_mm", 0.6)) * MM
    return dict(shrouded_rotor=True, t_shroud=float(sh.get("thickness_mm", 0.8)) * MM,
                seal_teeth_number=int(sh.get("seal_teeth", 3)),
                h_shroud_over_blade_length=H_SHROUD_OVER_L,
                s_ax_shroud_over_h_shroud=gap / (H_SHROUD_OVER_L * max(h_est, 1e-5)))


def _infeasible(msg: str, rpm: float, state: dict, u: float, c0: float, violation: float | None = None) -> TurbineDesign:
    return TurbineDesign(feasible=False, message=msg, rpm=rpm, shaft_power=0.0, mdot=state["mdot"],
                         p_t0=state["p_t0"], T_t0=state["T_t0"], eta_ts=0.0, eta_tt=0.0, u=u,
                         velocity_ratio=u / c0 if c0 else 0.0, v1=0.0, alpha1=0.0,
                         geometry={"violation": 1.0 if violation is None else violation,
                                   "precheck": violation is not None})


class DesignTimeout(RuntimeError):
    """A RocketTurbines solve ran past the per-design time budget."""


_DEADLINE = [math.inf]                   # perf_counter() time after which RocketTurbines aborts


def _install_deadline_hook() -> None:
    """Make RocketTurbines check the deadline on every entropy-rise evaluation (~2 ms each).
    Both its solvers (Aitken and the slow least_squares fallback) call it every iteration, so a
    solve can never overrun the budget by more than one evaluation."""
    from RocketTurbines.Turbine1D import Turbine1D
    if getattr(Turbine1D, "_deadline_hooked", False):
        return
    original = Turbine1D.calculate_entropy_rise

    def checked(self, *args, **kwargs):
        if time.perf_counter() > _DEADLINE[0]:
            raise DesignTimeout("per-design time limit reached")
        return original(self, *args, **kwargs)

    Turbine1D.calculate_entropy_rise = checked
    Turbine1D._deadline_hooked = True


def design_turbine(cfg: dict, trace: FluidsTrace, time_limit_s: float | None = None) -> TurbineDesign:
    """Size the turbine at the design point. time_limit_s caps the whole solve (used by the
    search so every design evaluation stays under a fixed budget); None = no limit."""
    _install_deadline_hook()
    _DEADLINE[0] = time.perf_counter() + time_limit_s if time_limit_s else math.inf
    try:
        return _design_turbine(cfg, trace)
    finally:
        _DEADLINE[0] = math.inf


def _design_turbine(cfg: dict, trace: FluidsTrace) -> TurbineDesign:
    from RocketTurbines.Turbine1D import Turbine1D

    tc = cfg["turbine"]
    bl = tc["blades"]
    lim = tc["limits"]
    p_amb = trace.ambient_pressure

    state = trace.at(float(tc["design_point_time_s"]))
    p_t0, T_t0, mdot, dh_is = state["p_t0"], state["T_t0"], state["mdot"], state["dh_is"]
    P_is = mdot * dh_is                  # real available power: efficiencies are referenced to this
    nozzle_type = str(bl.get("nozzle_type", "cd")).lower()
    if nozzle_type not in ("cd", "converging"):
        raise ValueError(f"turbine.blades.nozzle_type must be cd or converging, got '{nozzle_type}'")
    noz = None
    if nozzle_type == "converging":
        # The meanline sees the converging nozzle's (lower) equivalent jet; see converging_nozzle().
        noz = converging_nozzle(p_t0, T_t0, p_amb, trace.gas_model, cfg["fluids"].get("gas", "air"))
        p_t0, dh_is = noz["p_t0_eff"], noz["dh_eff"]
    P_ref = mdot * dh_is                 # power available to the meanline (root-finder scale)
    rpm = float(tc["rpm"])
    D = float(tc["mean_diameter_mm"]) * MM
    u = math.pi * D * rpm / 60.0
    c0 = math.sqrt(2 * state["dh_is"])   # spouting velocity of the REAL available drop

    gas = matched_gas(p_t0, T_t0, p_amb, dh_is)
    phi_n = bl.get("nozzle_velocity_coefficient")
    loss_model = _loss_model(tc["loss_model"]["rotor_type"], tc["loss_model"]["extrapolation"],
                             None if phi_n is None else float(phi_n))
    phi = flow_coefficient(tc, gas, mdot, T_t0, dh_is, p_amb, u, D)

    # Cheap pre-check (no RocketTurbines call): skip designs far outside the limits. Blade height
    # is estimated as the target h/D ratio; the 50 % margin covers the difference to the real one.
    if tc.get("flow_coefficient") is None:
        h_est = float(tc["blade_height_over_diameter"]) * D
        n_noz = int(tc["nozzle_count"])
        if str(bl.get("nozzle_shape", "slot")).lower() == "slot":
            throat_est = trace.nozzle_throat_area / (n_noz * h_est)
        else:
            throat_est = math.sqrt(4 * trace.nozzle_throat_area / (math.pi * n_noz))
        gross = {
            "tip speed": math.pi * (D + h_est) * rpm / 60.0 / float(lim["max_tip_speed_m_s"]) - 1,
            "tip diameter": (D + h_est) / (float(lim["max_tip_diameter_mm"]) * MM) - 1,
            "blade height": (1 - h_est / (float(lim["min_blade_height_mm"]) * MM)
                             if lim.get("min_blade_height_mm") is not None else -1.0),
            "nozzle throat": 1 - throat_est / (float(lim["min_nozzle_throat_mm"]) * MM),
        }
        worst = max(gross, key=gross.get)
        if gross[worst] > 0.5:
            return _infeasible(f"pre-check: {worst} far outside limit ({gross[worst]:+.0%})", rpm, state, u, c0,
                               violation=float(sum(max(v, 0.0) for v in gross.values())))

    fixed = dict(
        gas=gas, flow_coefficient=phi, reaction_isentropic_tt=float(tc["reaction"]),
        RPM=rpm, mdot=mdot, T_t0=T_t0, p_t0=p_t0,
        radial_clearance=float(bl["radial_clearance_mm"]) * MM,
        no_blades_stator=int(tc["nozzle_count"]), no_blades_rotor=int(bl["rotor_count"]),
        chord_over_pitch_stator=float(bl["chord_over_pitch_stator"]),
        chord_over_pitch_rotor=float(bl["chord_over_pitch_rotor"]),
        t_TE_stator=float(bl["trailing_edge_stator_mm"]) * MM, t_TE_rotor=float(bl["trailing_edge_rotor_mm"]) * MM,
        Ra_roughness=float(bl["roughness_ra_um"]) * UM, loss_model=loss_model,
        admission_fraction=float(tc["admission_fraction"]),
        partial_admission_rotor=str(bl["partial_admission_rotor"]),
        # axial gap nozzle exit -> rotor LE: fixed in mm (blades.axial_gap_mm) if given, else a pitch ratio
        s_ax_over_pitch_rotor=(float(bl["axial_gap_mm"]) * MM / (math.pi * D / int(bl["rotor_count"]))
                               if bl.get("axial_gap_mm") is not None else float(bl.get("axial_gap_over_pitch", 0.35))),
        rotor_width_to_chord=float(bl.get("rotor_width_to_chord", 1.0)),
        **_shroud_args(bl, float(tc["blade_height_over_diameter"]) * D),
        delta_s_estimate=[60.0, 40.0, 40.0])

    # Warm start: RocketTurbines iterates on the blade-row entropy rises; the previous call
    # (a nearby shaft power) is a far better initial guess than a fixed one.
    warm = list(fixed.pop("delta_s_estimate"))
    cache: dict[float, object] = {}

    def size(P: float):
        t = Turbine1D()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t.size_turbine(work_coefficient_tt=(P / mdot) / u**2, shaft_power=P, delta_s_estimate=list(warm),
                           **fixed)
        r = t.analysis_results_at_design_point
        ds = [r.get("delta_s_stator"), r.get("delta_s_rotor"), r.get("delta_s_rotor_additional")]
        if all(v is not None and np.isfinite(v) and v > 0 for v in ds):
            warm[:] = [max(float(v), 1.0) for v in ds]
        cache[P] = t
        return r["p_2"] - p_amb

    # Exit pressure falls as shaft power (efficiency) rises. Find P where p2 = ambient.
    # "Annulus area exceeds..." means the exit is so over-expanded the blade would be taller
    # than the radius: that's the p2 < ambient side (sign known, magnitude not).
    errors: set[str] = set()
    residuals: dict[float, float] = {}
    tol = 0.005 * p_amb                  # accept |p2 - p_amb| < 0.5 %

    def evaluate(frac: float):
        """-> residual [Pa], -inf for the over-expanded error side, None for other failures."""
        try:
            r = size(frac * P_ref)
            residuals[frac] = r
            return r
        except Exception as exc:  # noqa: BLE001 - any RocketTurbines failure
            msg = str(exc)
            errors.add(msg[:80])
            return -math.inf if "annulus area exceeds" in msg else None

    # 1) bracket: start at a typical efficiency and step outwards
    lo = hi = None                       # (frac, residual): lo has p2 > ambient, hi has p2 < ambient
    for frac in (0.42, 0.28, 0.58, 0.16, 0.74, 0.07, 0.90, 0.03):
        if lo is not None and frac < lo[0] or hi is not None and frac > hi[0]:
            continue                     # already outside the bracket we have
        r = evaluate(frac)
        if r is None:
            continue
        if r > 0 and (lo is None or frac > lo[0]):
            lo = (frac, r)
        elif r <= 0 and (hi is None or frac < hi[0]):
            hi = (frac, r)
        if abs(r) < tol or (lo and hi and lo[0] < hi[0]):
            break
    best_ok = min(residuals, key=lambda f: abs(residuals[f])) if residuals else None
    bracketed = lo is not None and hi is not None and lo[0] < hi[0]
    converged = best_ok is not None and abs(residuals[best_ok]) < tol
    if not converged and not bracketed:
        # No sign change. If the closest design is within the same 3 % exit-pressure acceptance
        # used below, use it (the residual curve can peak just short of ambient); else infeasible.
        if not (best_ok is not None and abs(residuals[best_ok]) <= 0.03 * p_amb):
            ok = list(residuals.values())
            hint = f"p2-p_amb {min(ok):.0f}..{max(ok):.0f} Pa" if ok else ""
            return _infeasible(f"no ambient-exit design. {hint} {sorted(errors)[:1]}", rpm, state, u, c0)
    elif not converged:
        # 2) Illinois regula falsi (bisection when one end only has a sign)
        side = 0
        for _ in range(25):
            (fl, rl), (fh, rh) = lo, hi
            if math.isfinite(rh):
                mid = fh - rh * (fh - fl) / (rh - rl)
                mid = min(max(mid, fl + 0.05 * (fh - fl)), fh - 0.05 * (fh - fl))
            else:
                mid = 0.5 * (fl + fh)
            r = evaluate(mid)
            if r is None:
                break                    # solver failure inside the bracket: keep the best so far
            if abs(r) < tol or fh - fl < 1e-3:
                break
            if r > 0:
                lo = (mid, r)
                if side == 1 and math.isfinite(hi[1]):
                    hi = (hi[0], 0.5 * hi[1])
                side = 1
            else:
                hi = (mid, r)
                if side == -1:
                    lo = (lo[0], 0.5 * lo[1])
                side = -1
    best = min(residuals, key=lambda f: abs(residuals[f]))
    if abs(residuals[best]) > 0.03 * p_amb:
        return _infeasible(f"exit pressure off ambient by {residuals[best]:.0f} Pa "
                           f"(annulus/solver limit) {sorted(errors)[:1]}", rpm, state, u, c0)

    t = cache[best * P_ref]
    r = t.analysis_results_at_design_point
    geometry = dict(D_mean=t.D_mean, D_tip=t.D_tip, D_hub=t.D_hub, D_euler=t.D_Euler, blade_height=t.l_rotor,
                    rotor_chord=t.c_rotor, rotor_pitch=t.p_rotor, rotor_width=t.width_rotor,
                    stator_chord=t.c_stator, stator_pitch=t.p_stator, axial_gap=t.s_ax,
                    tip_speed=math.pi * t.D_tip * rpm / 60.0, stator_exit_mach=r["M_s1"],
                    nozzle_throat_area=trace.nozzle_throat_area,
                    nozzle_throat_diameter=nozzle_throat_diameter(cfg), effective_cp=gas.Cp,
                    alpha1_deg=math.degrees(float(r["alpha_1"])), flow_coefficient=phi)
    # Exit/throat area ratio by continuity with the real (lossy) exit state; fall back to isentropic.
    eps = mdot / (float(r["rho_1"]) * float(r["v_1"]) * trace.nozzle_throat_area)
    if not (1.0 <= eps < 50):
        eps = nozzle_area_ratio(float(r["M_s1_ideal"]), gas.gamma)
    if nozzle_type == "converging":
        eps = 1.0                        # exit = throat; expansion to ambient happens outside
    geometry.update(nozzle_geometry(cfg, trace.nozzle_throat_area, t.l_stator, eps, float(r["alpha_1"]),
                                    t.p_stator))
    geometry["nozzle_type"] = nozzle_type
    if noz is not None:
        geometry.update(nozzle_p_star=noz["p_star"], nozzle_v_star=noz["v_star"], nozzle_v_eff=noz["v_eff"],
                        nozzle_v_full=noz["v_full"], nozzle_underexpansion_loss=noz["underexpansion_loss"],
                        nozzle_p_t0_equivalent=noz["p_t0_eff"])
    losses = {}
    for source in (r, t.blade_row_results_at_design_point or {}, t.loss_model_results_at_design_point or {}):
        for k, v in source.items():
            if k.startswith("zeta") and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                losses[k] = float(v)

    # Normalised limit violations (0 = feasible). The optimiser uses the sum as a penalty.
    sh = bl.get("shroud") or {}
    shroud_t = float(sh.get("thickness_mm", 0.8)) * MM if sh.get("enabled") else 0.0
    violations = {
        "tip speed": geometry["tip_speed"] / float(lim["max_tip_speed_m_s"]) - 1,
        "blade height": (1 - geometry["blade_height"] / (float(lim["min_blade_height_mm"]) * MM)
                         if lim.get("min_blade_height_mm") is not None else -1.0),   # null = no limit
        "tip diameter": (geometry["D_tip"] + 2 * shroud_t) / (float(lim["max_tip_diameter_mm"]) * MM) - 1,
        # smallest throat dimension of the nozzle the meanline actually implies (slot width / hole diameter)
        "nozzle throat": 1 - geometry["nozzle_throat_min_dim"] / (float(lim["min_nozzle_throat_mm"]) * MM),
    }
    # Shroud ring hoop stress: treated as a free thin ring spinning at its mid-thickness radius,
    # sigma = rho * u_ring^2 (conservative: the blades' support of the ring is ignored, the blades' own
    # pull on it is too - for a thin 0.8 mm ring the two are of similar size).
    if shroud_t > 0:
        mat = tc.get("material") or {}
        rho_m = float(mat.get("density_kg_m3", 1010.0))
        u_ring = math.pi * (geometry["D_tip"] + shroud_t) * rpm / 60.0
        sigma = rho_m * u_ring**2
        geometry.update(shroud_hoop_stress=sigma,
                        shroud_hoop_safety_factor=float(mat.get("tensile_strength_mpa", 48.0)) * 1e6 / sigma)
        if lim.get("min_shroud_hoop_safety_factor") is not None:
            violations["shroud hoop stress"] = (float(lim["min_shroud_hoop_safety_factor"])
                                                / geometry["shroud_hoop_safety_factor"] - 1)
    if geometry["nozzle_shape"] == "round":
        # drilled holes: the jet must cover most of the blade height and the hole footprints
        # (stretched by 1/cos(alpha1)) must fit side by side in the admitted arc
        k = float(lim.get("round_nozzle_max_blade_over_jet", 1.5))
        violations["blade taller than jet"] = geometry["blade_height"] / (k * geometry["nozzle_exit_height"]) - 1
        violations["nozzle footprint"] = geometry["nozzle_footprint"] / t.p_stator - 1
    # Jet must land on the blades. A converging nozzle's jet leaves under-expanded and swells to its
    # fully expanded area A_j = mdot / (n rho1 v1) right after the exit, then spreads (half-angle
    # turbine.blades.jet_spread_half_angle_deg) over the path nozzle exit -> rotor LE = s_ax / cos(alpha1),
    # which is ~6x the axial gap at 80 deg. The meanline assumes the whole jet enters the blades, so a
    # jet taller than the blade is unmodelled loss. Round: jet diameter; slot: height grows isotropically.
    n_noz = max(int(t.no_blades_stator), 1)
    A_jet = float(mdot) / (n_noz * float(r["rho_1"]) * float(r["v_1"]))
    if geometry["nozzle_shape"] == "round":
        h_jet0 = math.sqrt(4 * A_jet / math.pi)
    else:
        A_exit = geometry["nozzle_exit_width"] * geometry["nozzle_exit_height"]
        h_jet0 = geometry["nozzle_exit_height"] * math.sqrt(max(A_jet / A_exit, 1.0))
    path = float(t.s_ax) / max(math.cos(float(r["alpha_1"])), 1e-3)
    spread = math.radians(float(bl.get("jet_spread_half_angle_deg", 4.0)))
    h_jet = h_jet0 + 2 * path * math.tan(spread)
    geometry.update(jet_height_expanded=h_jet0, jet_path_to_rotor=path, jet_height_at_rotor=h_jet)
    # Blade OVERLAP: the meanline blade height is the expanded-jet height (continuity at the rotor inlet),
    # so the BUILT rotor blades are made tall enough to catch the spread jet (standard practice: rotor
    # taller than the nozzle by an overlap). Losses stay on the meanline height (conservative); the
    # built height drives the tip diameter, the printable-height limit and the CAD export.
    hb = max(geometry["blade_height"], h_jet)
    geometry.update(blade_height_built=hb, D_tip_built=geometry["D_mean"] + hb, D_hub_built=geometry["D_mean"] - hb)
    violations["tip diameter"] = (geometry["D_tip_built"] + 2 * shroud_t) / (float(lim["max_tip_diameter_mm"]) * MM) - 1
    if lim.get("min_blade_height_mm") is not None:
        violations["blade height"] = 1 - hb / (float(lim["min_blade_height_mm"]) * MM)
    # Round jets: the meanline flow band (height h over the admitted arc) must be the jet itself, i.e. h ~ the
    # expanded jet diameter. A much thinner band spreads the flow over a longer arc than n round jets cover,
    # understating the partial-admission loss.
    if geometry["nozzle_shape"] == "round" and lim.get("min_meanline_height_over_round_jet") is not None:
        violations["meanline band vs round jet"] = 1 - geometry["blade_height"] / (
            float(lim["min_meanline_height_over_round_jet"]) * h_jet0)
    if lim.get("max_jet_height_over_blade") is not None:
        violations["jet overflows blade"] = h_jet / (float(lim["max_jet_height_over_blade"]) * hb) - 1
    if lim.get("min_radial_clearance_mm") is not None:      # axial gap is a printed clearance too
        violations["axial gap"] = 1 - float(t.s_ax) / (float(lim["min_radial_clearance_mm"]) * MM)
    # Blade angles. The rotor EXIT METAL angle is the blade-row exit flow angle (beta_2_blade: blade
    # aerodynamic losses only, equal-area continuity). RocketTurbines' stage beta_2 additionally folds
    # partial-admission / disk-friction / leakage losses into the exit velocity triangle - those are work
    # losses (drag on the wheel), not a change of the flow leaving the blade, so beta_2 is NOT the blade
    # shape. It is kept as beta2_stage_deg for reference.
    # Roughness relative to the rotor chord, and whether it is past Traupel's chart (loss saturates there)
    ks_over_c = float(t.sand_grain_roughness) / float(t.c_rotor)
    geometry.update(sand_grain_roughness=float(t.sand_grain_roughness), ks_over_chord_rotor=ks_over_c,
                    roughness_beyond_chart=ks_over_c > TRAUPEL_MAX_KS_OVER_CHORD)
    br = t.blade_row_results_at_design_point or {}
    beta2_blade = float(br.get("beta_2_blade", r["beta_2"]))
    w2_blade = float(br.get("w_2_blade", r["w_2"]))
    geometry.update(beta1_deg=math.degrees(float(r["beta_1"])), beta2_deg=math.degrees(beta2_blade),
                    beta2_stage_deg=math.degrees(float(r["beta_2"])),
                    blade_asymmetry_deg=abs(math.degrees(float(r["beta_1"]) + beta2_blade)))

    # Printability (SLS): free gap between neighbouring rotor blades. At the edges the gap normal to the
    # flow is pitch*cos(beta) - t (t = edge thickness, normal to the surface); the binding value is the
    # narrowest gap anywhere in the passage, measured on the actual blade outline exported to CAD
    # (thickness grows to ~2 t_edge mid-chord).
    from sizer.turbine.blading import rotor_throat
    t_edge = float(t.t_TE_rotor)
    o_in = t.p_rotor * math.cos(float(r["beta_1"])) - t_edge
    o_out = t.p_rotor * math.cos(beta2_blade) - t_edge
    throat = rotor_throat(float(t.width_rotor), float(t.p_rotor), float(r["beta_1"]), beta2_blade,
                          t_edge, float(t.c_rotor))
    geometry.update(rotor_passage_inlet=o_in, rotor_passage_exit=o_out,
                    rotor_passage_min=min(o_in, o_out, throat))
    if lim.get("min_passage_mm") is not None:
        violations["rotor passage"] = 1 - geometry["rotor_passage_min"] / (float(lim["min_passage_mm"]) * MM)
    if lim.get("min_radial_clearance_mm") is not None:
        violations["tip clearance"] = 1 - float(bl["radial_clearance_mm"]) / float(lim["min_radial_clearance_mm"])
    if lim.get("min_wall_mm") is not None:
        thinnest = min(float(bl["trailing_edge_stator_mm"]), float(bl["trailing_edge_rotor_mm"]))
        violations["blade wall"] = 1 - thinnest / float(lim["min_wall_mm"])

    # Impulse diagnostics (reported, not limits). With turbine.reaction = 0 the meanline puts all the
    # expansion in the nozzle, so p1 = p2 and R_p = 0 by construction. w2/w1 (rotor velocity coefficient)
    # and R_h (= -rotor dissipation / stage drop when p1 = p2) are outputs of the loss model, which the
    # energy objective already penalises; as hard limits they would only reject designs.
    p1, p2 = float(r["p_1"]), float(r["p_2"])
    R_p = (p1 - p2) / (float(r["p_t0"]) - p2)
    w_ratio = w2_blade / float(r["w_1"])             # blade velocity coefficient (aero losses only)
    geometry.update(pressure_reaction=R_p, relative_velocity_ratio=w_ratio,
                    relative_velocity_ratio_stage=float(r["w_2"]) / float(r["w_1"]))
    if lim.get("max_nozzle_angle_deg") is not None:
        violations["nozzle angle"] = abs(geometry["alpha1_deg"]) / float(lim["max_nozzle_angle_deg"]) - 1
    problems = [f"{k} limit ({v:+.1%})" for k, v in violations.items() if v > 1e-3]   # 0.1% tolerance
    geometry["violation"] = float(sum(max(v, 0.0) for v in violations.values()))

    return TurbineDesign(
        feasible=not problems, message="; ".join(problems) or "ok", rpm=rpm,
        shaft_power=float(r["P_shaft"]), mdot=mdot, p_t0=state["p_t0"], T_t0=T_t0,
        eta_ts=float(r["P_shaft"]) / P_is, eta_tt=float(r["eta_tt"]), u=float(r["u"]),
        velocity_ratio=float(r["u"]) / c0, v1=float(r["v_1"]), alpha1=float(r["alpha_1"]),
        geometry=geometry, losses=losses, raw=t)
