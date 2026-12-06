"""Blade / nozzle geometry drawing for a sized turbine.

Built from the RocketTurbines meanline result (no extra solver):
  * Cascade (blade-to-blade) view at the mean diameter, unwrapped: the stator
    C-D nozzles inclined at alpha1 and the rotor impulse blades from beta1 to beta2.
  * Front (axial) view: rotor annulus, all blades, admitted arc and nozzle positions.
  * Meridional view: hub/tip, stator and rotor rows, axial gap.
  * Velocity triangles at rotor inlet and exit.

Geometry conventions (as in RocketTurbines): angles measured from the axial
direction, x = axial (flow direction), y = circumferential (blade motion).
Rotor profiles are illustrative: circular-arc-like camber (quadratic Bezier)
matching the inlet/exit metal angles, with an impulse-style thickness
distribution giving a near-constant-area passage. Nozzles are drawn as round
conical C-D nozzles (throat from the fluids side, exit area from the stator
exit Mach number).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sizer.interfaces import TurbineDesign

INK, STATOR, ROTOR, FLOW, MUTED = "#1f2933", "#257de0", "#f47230", "#00a37a", "#9aa5b1"


def blade_geometry(design: TurbineDesign) -> dict:
    """Everything needed to draw (and report) the blades, in metres / radians."""
    t = design.raw
    r = t.analysis_results_at_design_point
    g = design.geometry
    # exit METAL angle = blade-row exit flow angle (see design.py: stage beta_2 includes wheel losses)
    beta1, beta2 = float(r["beta_1"]), math.radians(design.geometry["beta2_deg"])
    # blade-to-blade (cascade-plane) nozzle widths; slot: A/(n h), round: hole diameter
    d_t, d_e, eps = g["nozzle_throat_width"], g["nozzle_exit_width"], g["nozzle_area_ratio"]
    half_angle = math.radians(7.0)
    diverging_len = (d_e - d_t) / 2 / math.tan(half_angle)
    return dict(
        # BUILT blade (with overlap to catch the spread jet, see design.py); meanline height kept too
        D_mean=t.D_mean, D_hub=g.get("D_hub_built", t.D_hub), D_tip=g.get("D_tip_built", t.D_tip),
        blade_height=g.get("blade_height_built", t.l_rotor), blade_height_meanline=t.l_rotor,
        n_rotor=int(t.no_blades_rotor), n_stator=int(t.no_blades_stator), admission=float(t.admission_fraction),
        rotor_pitch=t.p_rotor, rotor_chord=t.c_rotor, rotor_width=t.width_rotor, stator_pitch=t.p_stator,
        axial_gap=t.s_ax, t_TE_rotor=t.t_TE_rotor, alpha1=float(r["alpha_1"]), beta1=beta1, beta2=beta2,
        alpha2=float((t.blade_row_results_at_design_point or r).get("alpha_2_blade", r["alpha_2"])), nozzle_throat_d=d_t, nozzle_exit_d=d_e, nozzle_area_ratio=eps,
        nozzle_shape=g["nozzle_shape"], nozzle_exit_h=g["nozzle_exit_height"],
        nozzle_half_angle=half_angle, nozzle_diverging_length=diverging_len,
        u=float(r["u"]), v1=float(r["v_1"]), w1=float(r["w_1"]), v2=float((t.blade_row_results_at_design_point or r).get("v_2_blade", r["v_2"])),
        w2=float((t.blade_row_results_at_design_point or r).get("w_2_blade", r["w_2"])),
    )


def rotor_camber(width: float, chord: float, beta1: float, beta2: float, n: int = 120):
    """Rotor camber line (x axial, y circumferential), LE at (0, 0), as a cubic Bezier that matches
    ALL of: inlet metal angle beta1, exit metal angle beta2 (from axial), axial width and chord.
    The TE sits at (width, +-sqrt(chord^2 - width^2)); the sign follows the mean blade direction."""
    stagger_y = math.sqrt(max(chord**2 - width**2, 0.0))
    sign = 1.0 if (math.tan(beta1) + math.tan(beta2)) >= 0 else -1.0
    p0, p3 = np.array([0.0, 0.0]), np.array([width, sign * stagger_y])
    d = chord / 3.0
    p1 = p0 + d * np.array([math.cos(beta1), math.sin(beta1)])
    p2 = p3 - d * np.array([math.cos(beta2), math.sin(beta2)])
    s = np.linspace(0, 1, n)[:, None]
    pts = (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s**2 * p2 + s**3 * p3
    return pts, s[:, 0]


def rotor_thickness(s: np.ndarray, pitch: float, t_edge: float) -> np.ndarray:
    """Thickness distribution along the camber: t_edge at LE/TE, max at mid-chord of
    min(2*t_edge, 0.35*pitch) (never thinner than t_edge)."""
    t_max = max(t_edge, min(2 * t_edge, 0.35 * pitch))
    return t_edge + (t_max - t_edge) * np.sin(np.pi * s) ** 1.2


def rotor_profile(width: float, pitch: float, beta1: float, beta2: float, t_edge: float,
                  chord: float | None = None) -> np.ndarray:
    """Closed rotor blade outline (x axial, y circumferential), LE at x=0. Thickness is applied
    normal to the camber; ends are flat with thickness t_edge."""
    camber, s = rotor_camber(width, chord if chord else width, beta1, beta2)
    d = np.gradient(camber, axis=0)
    normal = np.column_stack([-d[:, 1], d[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    thick = rotor_thickness(s, pitch, t_edge)
    upper = camber + normal * thick[:, None] / 2
    lower = camber - normal * thick[:, None] / 2
    return np.vstack([upper, lower[::-1], upper[:1]])


def rotor_throat(width: float, pitch: float, beta1: float, beta2: float, t_edge: float,
                 chord: float | None = None) -> float:
    """Narrowest free gap between neighbouring rotor blades: minimum distance between the blade
    outline (rotor_profile, the exact shape exported to CAD) and the same outline shifted one pitch."""
    prof = rotor_profile(width, pitch, beta1, beta2, t_edge, chord)[:-1]
    other = prof + np.array([0.0, pitch])
    d2 = ((prof[:, None, :] - other[None, :, :]) ** 2).sum(axis=-1)
    return float(np.sqrt(d2.min()))


def nozzle_profile(bg: dict) -> dict:
    """Nozzle passage walls in the blade-to-blade plane (x axial, y circumferential), exit-centre
    at (0, 0), axis inclined at alpha1 from axial. Returns both walls (mm-free, metres)."""
    a1 = bg["alpha1"]
    axis_dir = np.array([math.cos(a1), math.sin(a1)])
    perp = np.array([-math.sin(a1), math.cos(a1)])
    dt, de, Ldiv = bg["nozzle_throat_d"], bg["nozzle_exit_d"], bg["nozzle_diverging_length"]
    Lconv = max(1.2 * dt, 0.5 * de)
    exit_c = np.zeros(2)
    throat_c = exit_c - axis_dir * Ldiv
    inlet_c = throat_c - axis_dir * Lconv
    walls = {}
    for name, sgn in (("wall_left", 1), ("wall_right", -1)):
        walls[name] = np.array([inlet_c + sgn * perp * dt, throat_c + sgn * perp * dt / 2,
                                exit_c + sgn * perp * de / 2])
    return dict(**walls, inlet_center=inlet_c, throat_center=throat_c, exit_center=exit_c,
                converging_length=Lconv, diverging_length=Ldiv)


def export_cad(design: TurbineDesign, out_dir: Path) -> list[Path]:
    """CAD hand-off files (all lengths mm, angles deg):
      cad_geometry.json        every dimension needed to model rotor + nozzle block
      rotor_blade_profile.csv  closed rotor section outline at the mean diameter (x axial, y circumferential)
      rotor_camber_line.csv    rotor camber line
      nozzle_profile.csv       nozzle passage walls in the blade-to-blade plane
    See docs/CAD_REFERENCE.md for definitions and conventions."""
    import csv
    import json
    bg = blade_geometry(design)
    g, t = design.geometry, design.raw
    mm = 1e3
    out_dir.mkdir(parents=True, exist_ok=True)
    camber, _ = rotor_camber(bg["rotor_width"], bg["rotor_chord"], bg["beta1"], bg["beta2"])
    prof = rotor_profile(bg["rotor_width"], bg["rotor_pitch"], bg["beta1"], bg["beta2"], bg["t_TE_rotor"],
                         chord=bg["rotor_chord"])
    noz = nozzle_profile(bg)
    files = []

    def write(name, header, rows):
        path = out_dir / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        files.append(path)

    write("rotor_blade_profile.csv", ["x_axial_mm", "y_circumferential_mm"], np.round(prof * mm, 5).tolist())
    write("rotor_camber_line.csv", ["x_axial_mm", "y_circumferential_mm"], np.round(camber * mm, 5).tolist())
    rows = []
    for wall in ("wall_left", "wall_right"):
        for label, pt in zip(("inlet", "throat", "exit"), noz[wall]):
            rows.append([wall, label, round(pt[0] * mm, 5), round(pt[1] * mm, 5)])
    write("nozzle_profile.csv", ["wall", "station", "x_axial_mm", "y_circumferential_mm"], rows)

    adm_deg = 360.0 * bg["admission"]
    n_s = bg["n_stator"]
    centres = [(-adm_deg / 2 + (k + 0.5) * adm_deg / n_s) for k in range(n_s)]
    cad = {
        "units": "mm, deg",
        "rotor": {
            "D_tip": bg["D_tip"] * mm, "D_hub": bg["D_hub"] * mm, "D_mean": bg["D_mean"] * mm,
            "blade_height": bg["blade_height"] * mm, "blade_count": bg["n_rotor"],
            "pitch_at_D_mean": bg["rotor_pitch"] * mm, "chord": bg["rotor_chord"] * mm,
            "axial_width": bg["rotor_width"] * mm, "stagger_y_offset_TE": float(camber[-1, 1] * mm),
            "inlet_metal_angle_beta1_from_axial": math.degrees(bg["beta1"]),
            "exit_metal_angle_beta2_from_axial": math.degrees(bg["beta2"]),
            "turning_beta1_minus_beta2": math.degrees(bg["beta1"] - bg["beta2"]),
            "LE_thickness": bg["t_TE_rotor"] * mm, "TE_thickness": bg["t_TE_rotor"] * mm,
            "max_thickness": float(rotor_thickness(np.array([0.5]), bg["rotor_pitch"], bg["t_TE_rotor"])[0] * mm),
            "passage_opening_inlet": g["rotor_passage_inlet"] * mm, "passage_opening_exit": g["rotor_passage_exit"] * mm, "passage_narrowest": g["rotor_passage_min"] * mm,
            "tip_clearance_radial": t.s_r * mm,
            "shroud": ({"enabled": True, "ring_thickness_radial": t.t_shroud * mm,
                        "ring_outer_diameter": (bg["D_tip"] + 2 * t.t_shroud) * mm,
                        "ring_axial_width": bg["rotor_width"] * mm,
                        "seal_teeth": int(t.seal_teeth_number),
                        "seal_teeth_spacing_axial": t.seal_teeth_spacing * mm,
                        "seal_radial_clearance": t.s_r * mm,
                        "casing_bore_over_teeth": (bg["D_tip"] + 2 * t.t_shroud + 2 * t.s_r) * mm,
                        "note": "axial gaps shroud-to-casing: use >= 0.6 mm (print floor)"}
                       if getattr(t, "shrouded_rotor", False) else {"enabled": False}),
            "partial_admission_rotor": str(t.partial_admission_rotor),
            "design_rpm": design.rpm, "rotation": "blades move toward +y (circumferential) in the cascade view",
        },
        "nozzles": {
            "type": g.get("nozzle_type", "cd"), "shape": g["nozzle_shape"], "count": n_s,
            "angle_alpha1_from_axial": math.degrees(bg["alpha1"]),
            "throat_width": g["nozzle_throat_width"] * mm, "throat_height_radial": g["nozzle_throat_height"] * mm,
            "exit_width": g["nozzle_exit_width"] * mm, "exit_height_radial": g["nozzle_exit_height"] * mm,
            "area_ratio_exit_over_throat": g["nozzle_area_ratio"],
            "converging_length_along_axis": noz["converging_length"] * mm,
            "diverging_length_along_axis": noz["diverging_length"] * mm,
            "total_throat_area_mm2": design.geometry["nozzle_throat_area"] * mm**2,
            "radius_of_nozzle_centreline": bg["D_mean"] / 2 * mm,
            "admission_arc": adm_deg, "nozzle_centre_angles_in_arc": centres,
            "axial_gap_nozzle_exit_to_rotor_LE": bg["axial_gap"] * mm,
        },
    }
    path = out_dir / "cad_geometry.json"
    path.write_text(json.dumps(cad, indent=2), encoding="utf-8")
    files.append(path)
    return files


def plot_blading(design: TurbineDesign, path: Path, n_rotor_pitches: int | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle, Polygon, Wedge

    bg = blade_geometry(design)
    mm = 1e3
    fig = plt.figure(figsize=(16, 10), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], height_ratios=[1, 1])
    ax_c = fig.add_subplot(gs[:, 0])
    ax_f = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 1])
    ax_v = fig.add_subplot(gs[:, 2])

    # ---------------- cascade view (unwrapped at mean diameter) ----------------
    p_r, p_s = bg["rotor_pitch"] * mm, bg["stator_pitch"] * mm
    W, gap = bg["rotor_width"] * mm, bg["axial_gap"] * mm
    a1 = bg["alpha1"]
    dt, de, Ldiv = bg["nozzle_throat_d"] * mm, bg["nozzle_exit_d"] * mm, bg["nozzle_diverging_length"] * mm
    Lconv = max(1.2 * dt, 0.5 * de)
    n_s = bg["n_stator"]
    arc_len = bg["admission"] * math.pi * bg["D_mean"] * mm
    # Window: one nozzle pitch (or the whole arc for a single nozzle), at least 12 rotor pitches,
    # centred on the middle nozzle. Unwrapped at the mean diameter.
    if n_rotor_pitches is not None:
        span = n_rotor_pitches * p_r
    else:
        span = max(min(1.5 * p_s if n_s > 1 else arc_len, 40 * p_r), 12 * p_r, 3 * de)
    y_lo, y_hi = -span / 2, span / 2

    # Nozzles: exit plane at x = 0, centred along the admitted arc, axis inclined at alpha1.
    axis_dir = np.array([math.cos(a1), math.sin(a1)])
    perp = np.array([-math.sin(a1), math.cos(a1)])
    offsets = (np.arange(n_s) - (n_s - 1) / 2) * p_s
    shift = offsets[n_s // 2]               # centre the window on the middle nozzle
    for k, yc in enumerate(offsets - shift):
        if not (y_lo - 2 * de < yc < y_hi + 2 * de):
            continue
        exit_c = np.array([0.0, yc])
        throat_c = exit_c - axis_dir * Ldiv
        inlet_c = throat_c - axis_dir * Lconv
        wall = []
        for sgn in (1, -1):
            pts = [inlet_c + sgn * perp * dt, throat_c + sgn * perp * dt / 2, exit_c + sgn * perp * de / 2]
            wall.append(np.array(pts))
            ax_c.plot(*np.array(pts).T, color=STATOR, lw=1.8)
        poly = np.vstack([wall[0], wall[1][::-1]])
        ax_c.add_patch(Polygon(poly, closed=True, color=STATOR, alpha=0.12, lw=0))
        ax_c.annotate("", xy=exit_c + axis_dir * 0.6 * gap, xytext=throat_c, arrowprops=dict(arrowstyle="->", color=FLOW, lw=1))
        if k == 0:
            ax_c.plot(*throat_c, "o", ms=3, color=STATOR)
    # Admitted arc and the solid stator face between nozzles.
    arc_lo, arc_hi = offsets[0] - shift - p_s / 2, offsets[-1] - shift + p_s / 2
    ax_c.plot([0, 0], [y_lo, max(min(arc_lo, y_hi), y_lo)], color=MUTED, lw=3)
    ax_c.plot([0, 0], [min(max(arc_hi, y_lo), y_hi), y_hi], color=MUTED, lw=3)

    # Rotor blades.
    prof = rotor_profile(W / mm, p_r / mm, bg["beta1"], bg["beta2"], bg["t_TE_rotor"], chord=bg["rotor_chord"]) * mm
    prof[:, 0] += gap
    k0 = int(math.floor((y_lo - prof[:, 1].max()) / p_r))
    k1 = int(math.ceil((y_hi - prof[:, 1].min()) / p_r))
    for k in range(k0, k1 + 1):
        pts = prof + np.array([0, k * p_r])
        ax_c.add_patch(Polygon(pts, closed=True, facecolor=ROTOR, edgecolor=INK, lw=0.8, alpha=0.85))
    x_lo = min(-(Ldiv + Lconv) * math.cos(a1) - dt, -W)
    x_hi = gap + W + 0.6 * max(W, gap)
    ax_c.annotate("u", xy=(x_hi - 0.25 * max(W, gap), y_hi - 0.05 * span),
                  xytext=(x_hi - 0.25 * max(W, gap), y_hi - 0.2 * span),
                  arrowprops=dict(arrowstyle="->", color=INK), fontsize=9, ha="center")
    ax_c.set(xlim=(x_lo, x_hi), ylim=(y_lo, y_hi), aspect="equal",
             xlabel="axial [mm]", ylabel="circumferential at mean diameter [mm]",
             title=f"Cascade, unwrapped at D_mean = {bg['D_mean'] * mm:.1f} mm\n"
                   f"stator: {n_s} {'converging' if design.geometry.get('nozzle_type') == 'converging' else 'C-D'} nozzle(s), rotor: {bg['n_rotor']} blades")
    shape = "slot width" if bg["nozzle_shape"] == "slot" else "Ø"
    ax_c.text(0.02, 0.01, f"nozzle ({bg['nozzle_shape']}) throat {shape} {dt:.2f} mm, exit {de:.2f} mm (area ratio {bg['nozzle_area_ratio']:.2f}), "
              f"α1 = {math.degrees(a1):.1f}°\nrotor β1 = {math.degrees(bg['beta1']):.1f}°, β2 = {math.degrees(bg['beta2']):.1f}°, "
              f"pitch {p_r:.2f} mm, axial width {W:.2f} mm, gap {gap:.2f} mm",
              transform=ax_c.transAxes, fontsize=8, va="bottom", color=INK, zorder=10,
              bbox=dict(facecolor="white", alpha=0.9, edgecolor=MUTED))

    # ---------------- front view ----------------
    Rh, Rt, Rm = bg["D_hub"] / 2 * mm, bg["D_tip"] / 2 * mm, bg["D_mean"] / 2 * mm
    ax_f.add_patch(Circle((0, 0), Rt, fill=False, color=INK, lw=1))
    ax_f.add_patch(Circle((0, 0), Rh, fill=True, color=MUTED, alpha=0.3, lw=1))
    adm_deg = 360 * bg["admission"]
    ax_f.add_patch(Wedge((0, 0), Rt * 1.08, 90 - adm_deg / 2, 90 + adm_deg / 2, width=Rt * 1.08 - Rh,
                         color=STATOR, alpha=0.15, lw=0))
    for th in np.linspace(0, 2 * np.pi, bg["n_rotor"], endpoint=False):
        ax_f.plot([Rh * np.cos(th), Rt * np.cos(th)], [Rh * np.sin(th), Rt * np.sin(th)], color=ROTOR, lw=0.8)
    foot = de / max(math.cos(a1), 1e-3)      # exit opening stretched along the circumference
    he = bg["nozzle_exit_h"] * mm
    for yc in offsets:
        th = math.pi / 2 - yc / Rm
        dth = foot / Rm / 2
        ax_f.add_patch(Wedge((0, 0), Rm + he / 2, math.degrees(th - dth), math.degrees(th + dth),
                             width=he, color=STATOR, alpha=0.9))
    lim = Rt * 1.15
    ax_f.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="[mm]",
             title=f"Front view: Ø{2 * Rt:.1f} tip / Ø{2 * Rh:.1f} hub, admission {100 * bg['admission']:.0f}%")

    # ---------------- meridional view ----------------
    L_noz = (Ldiv + Lconv) * math.cos(a1)
    ax_m.add_patch(Polygon([[-L_noz, Rm - he / 2], [0, Rm - he / 2], [0, Rm + he / 2], [-L_noz, Rm + he / 2]],
                           color=STATOR, alpha=0.5, label="stator nozzle (projected)"))
    ax_m.add_patch(Polygon([[gap, Rh], [gap + W, Rh], [gap + W, Rt], [gap, Rt]], color=ROTOR, alpha=0.8, label="rotor blade row"))
    ax_m.plot([-L_noz - 2, gap + W + 2], [Rh, Rh], color=INK, lw=0.8)
    ax_m.plot([gap - 1, gap + W + 2], [Rt + design.raw.s_r * mm] * 2, color=INK, lw=0.8, ls="--", label="casing")
    ax_m.axhline(0, color=MUTED, lw=0.6, ls="-.")
    ax_m.set(xlabel="axial [mm]", ylabel="radius [mm]", title=f"Meridional: blade height {bg['blade_height'] * mm:.2f} mm",
             ylim=(0, Rt * 1.25), aspect="equal")
    ax_m.legend(fontsize=7, loc="lower right")

    # ---------------- velocity triangles ----------------
    u = bg["u"]
    v1 = bg["v1"] * np.array([math.cos(a1), math.sin(a1)])
    w1 = v1 - np.array([0, u])
    w2 = bg["w2"] * np.array([math.cos(bg["beta2"]), math.sin(bg["beta2"])])
    v2 = w2 + np.array([0, u])

    def arrow(ax, start, vec, color, label):
        ax.annotate("", xy=start + vec, xytext=start, arrowprops=dict(arrowstyle="->", color=color, lw=2))
        mid = start + vec / 2
        ax.text(*mid, f" {label}\n {np.linalg.norm(vec):.0f} m/s", color=color, fontsize=8)

    vmax = max(np.linalg.norm(v1), np.linalg.norm(w2), u)
    o1 = np.array([0.0, 0.0])
    o2 = np.array([max(abs(v1[0]), abs(w1[0])) + max(abs(w2[0]), abs(v2[0])) + 0.35 * vmax, 0.0])
    arrow(ax_v, o1, v1, STATOR, "v1")
    arrow(ax_v, o1, w1, ROTOR, "w1")
    arrow(ax_v, o1 + w1, np.array([0, u]), INK, "u")
    arrow(ax_v, o2, w2, ROTOR, "w2")
    arrow(ax_v, o2, v2, STATOR, "v2")
    arrow(ax_v, o2 + w2, np.array([0, u]), INK, "u")
    ax_v.set(aspect="equal", xlabel="axial velocity [m/s]", ylabel="circumferential velocity [m/s]",
             title="Velocity triangles: rotor inlet (left), exit (right)")
    pts = np.array([o1, o1 + v1, o1 + w1, o2, o2 + w2, o2 + v2])
    pad = 0.12 * vmax
    ax_v.set(xlim=(pts[:, 0].min() - pad, pts[:, 0].max() + 2.5 * pad),
             ylim=(pts[:, 1].min() - pad, pts[:, 1].max() + pad))
    ax_v.grid(alpha=0.3)

    fig.suptitle(f"Turbine blading — {design.rpm:.0f} rpm, u = {u:.0f} m/s, u/c0 = {design.velocity_ratio:.2f}, "
                 f"η_ts = {design.eta_ts:.2f}", fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return bg
