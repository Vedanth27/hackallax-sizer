"""Figures for the generator sizer. One shared style; every function writes one PNG.

Chart rules followed here: one y-axis per panel; time (ordered) is one hue stepping
light -> dark, categories take SERIES in fixed order; text is always ink, never the
series colour; two or more series get a legend plus a few direct labels, and a
direct label is dropped rather than drawn on top of a line or another label.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

from .match import operating_point, referred_torque, turbine_curves
from .turbine import RPM

SERIES = ("#257de0", "#f47230", "#00b894", "#6a4ce2")  # categorical hues, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MUTED = "#b9bfc8"                                       # de-emphasised bars
BLUES = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
         "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")  # one hue, light -> dark
SEQ = LinearSegmentedColormap.from_list("sizer_blues", BLUES)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.dpi": 100})
DOT = dict(marker="o", ms=9, mec="white", mew=1.6, ls="none", zorder=5)  # marker sitting on a line
DASH = (0, (4, 3))


# ---- shared helpers ---------------------------------------------------------------
def _ramp(n):
    """n colours for an ordered series: dark enough to read on white, light -> dark."""
    return [BLUES[int(round(i))] for i in np.linspace(3, len(BLUES) - 1, n)] if n > 1 else [SERIES[0]]


def _spread(n, k=4):
    """Indices of at most k of n series to label directly, always the first and last."""
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, min(n, k))})


def _suptitle(fig, text):
    """Figure title, top-left. Room for it is reserved by _layout(head=...)."""
    fig.text(0.01, 1 - 0.06 / fig.get_figheight(), text, ha="left", va="top", fontsize=13,
             fontweight="bold", color=INK)


def _layout(fig, head=0.0):
    """Fit the axes below `head` inches of header (figure title and legend row)."""
    fig.tight_layout(rect=(0, 0, 1, 1 - head / fig.get_figheight() if head else 0.99))


def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _legend_row(fig, handles, y_in=0.42):
    """One legend for all panels, in a row under the figure title."""
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=9.5,
               labelcolor=INK2, handlelength=1.8, columnspacing=1.6, borderaxespad=0,
               bbox_to_anchor=(0.012, 1 - y_in / fig.get_figheight()))


def _label(ax, text, spots, must=False, size=9.5, color=INK, avoid=(), pad=3, **kw):
    """Direct label at the first of `spots` that is free.

    A spot is (x, y, dx, dy, ha, va): a data point and an offset in points. It is free
    when the text box (grown by `pad` px) stays inside the axes and touches no line, no
    earlier label and none of the extra data-coordinate paths in `avoid`.
    If no spot is free the label is left out (the legend still names the series),
    unless `must`, which falls back to the first spot. Call after _layout()."""
    rend = ax.figure.canvas.get_renderer()

    def extent(t):  # box of the text alone, without any leader line
        if isinstance(t, Annotation):
            t.update_positions(rend)
        return Text.get_window_extent(t, rend)

    paths = [ln.get_transform().transform(ln.get_xydata()) for ln in ax.lines]
    paths += [ax.transData.transform(np.asarray(a, float)) for a in avoid]
    lines = []
    for p in paths:
        if len(p):  # resample so long straight segments cannot slip through a text box
            i, k = np.linspace(0, len(p) - 1, max(800, len(p))), np.arange(len(p))
            lines.append(np.column_stack([np.interp(i, k, p[:, 0]), np.interp(i, k, p[:, 1])]))
    taken = [extent(t) for t in ax.texts]
    frame = ax.bbox.padded(2)

    def place(spot):
        x, y, dx, dy, ha, va = spot
        return ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                           fontsize=size, color=color, **kw)

    for spot in spots:
        t = place(spot)
        b = extent(t).padded(pad)
        hit = (b.x0 < frame.x0 or b.x1 > frame.x1 or b.y0 < frame.y0 or b.y1 > frame.y1
               or any(b.overlaps(o) for o in taken)
               or any(((p[:, 0] > b.x0) & (p[:, 0] < b.x1) & (p[:, 1] > b.y0) & (p[:, 1] < b.y1)).any()
                      for p in lines))
        if not hit:
            return t
        t.remove()
    return place(spots[0]) if must else None


def _turbine_lines(turbine, times):
    """Turbine curves at each time, cut at free speed (no flat zero tail), with a colour each."""
    out = []
    for t, col in zip(times, _ramp(len(times))):
        c = turbine_curves(turbine, t)
        zero = np.nonzero(c["torque"] <= 0)[0]
        n = zero[0] + 1 if zero.size else c["omega"].size
        out.append({"t": t, "color": col, "rpm": c["omega"][:n] / RPM, "torque": c["torque"][:n],
                    "power": c["power"][:n], "rpm_peak": c["omega_peak"] / RPM, "p_peak": c["p_peak"]})
    return out


def _torque_spots(c):
    """Where a time label may sit on a torque curve: over its start, a quarter along, or under its start."""
    x, y, k = c["rpm"], c["torque"], len(c["rpm"]) // 4
    return [(x[0], y[0], 6, 4, "left", "bottom"), (x[k], y[k], 4, 4, "left", "bottom"),
            (x[0], y[0], 6, -11, "left", "top")]


def _time_handles(curves):
    return [Line2D([], [], color=c["color"], label=f"t = {c['t']:g} s") for c in curves]


def _speed_axes(axes, turbine, curves):
    for a in axes:
        a.set_xlabel("turbine speed, rpm")
        a.set_xlim(0, 1.05 * turbine.free_speed / RPM)
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_ylabel("torque at turbine shaft, N·m")
    axes[1].set_ylabel("shaft power, W")
    axes[0].set_ylim(0, 1.15 * max(max(c["torque"].max() for c in curves), 1e-9))
    axes[1].set_ylim(0, 1.2 * max(max(c["p_peak"] for c in curves), 1e-9))


# ---- turbine half -----------------------------------------------------------------
def plot_turbine_curves(turbine, times, path):
    """Turbine torque and shaft power against speed, one line per time [s] in `times`."""
    curves = _turbine_lines(turbine, times)
    fig, (a_t, a_p) = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True)
    for c in curves:
        a_t.plot(c["rpm"], c["torque"], color=c["color"])
        a_p.plot(c["rpm"], c["power"], color=c["color"])
        a_p.plot([c["rpm_peak"]], [c["p_peak"]], color=c["color"], **DOT)
    _speed_axes((a_t, a_p), turbine, curves)
    _suptitle(fig, "Turbine shaft curves through the run")
    multi = len(curves) > 1
    if multi:
        _legend_row(fig, _time_handles(curves))
    _layout(fig, head=0.75 if multi else 0.4)
    for i in _spread(len(curves)):
        c = curves[i]
        if multi:
            _label(a_t, f"{c['t']:g} s", _torque_spots(c))
        tag = f"{c['t']:g} s: {c['p_peak']:.0f} W" if multi else f"{c['p_peak']:.0f} W at {c['rpm_peak']:,.0f} rpm"
        x, y = c["rpm_peak"], c["p_peak"]
        _label(a_p, tag, [(x, y, 0, 8, "center", "bottom"), (x, y, 9, 6, "left", "bottom"),
                          (x, y, 0, -9, "center", "top")])
    _save(fig, path)


# ---- generator half ---------------------------------------------------------------
def plot_generator_curves(gen, resistances, path):
    """Generator braking torque and efficiency against speed for each load resistance."""
    curves = [gen.curves(r) for r in resistances]
    single = len(curves) == 1
    fig, (a_t, a_e) = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, r, col in zip(curves, resistances, SERIES):
        a_t.plot(c["rpm"], c["torque"], color=col, label=f"{r:g} Ω")
        a_e.plot(c["rpm"], 100 * c["efficiency"], color=col, label=f"{r:g} Ω")
        end = f"{c['torque'][-1]:.1f} N·m" if single else f"{r:g} Ω"
        a_t.annotate(end, (c["rpm"][-1], c["torque"][-1]), xytext=(-6, 6),
                     textcoords="offset points", ha="right", fontsize=9.5, color=INK)
        if single:
            a_e.annotate(f"{100 * c['efficiency'][-1]:.0f} %", (c["rpm"][-1], 100 * c["efficiency"][-1]),
                         xytext=(-6, -14), textcoords="offset points", ha="right", fontsize=9.5, color=INK)
    if single:
        c, r = curves[0], resistances[0]
        ceil = 100 * c["efficiency_ceiling"]
        a_e.axhline(ceil, color=INK2, lw=1, ls=DASH)
        a_e.text(c["rpm"][-1], ceil + 1.5, f"ceiling R / (R + Rw) = {ceil:.0f} %", ha="right",
                 fontsize=9, color=INK2)
        a_t.annotate(f"{gen.t_nl:.2f} N·m friction at standstill", (0, gen.t_nl), xytext=(0.04, 0.42),
                     textcoords="axes fraction", fontsize=9, color=INK2,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=3))
    else:
        a_t.legend(title="load resistance", frameon=False, loc="upper left")
    a_t.set_ylabel("torque at generator shaft, N·m")
    a_e.set_ylabel("efficiency, %")
    for a in (a_t, a_e):
        a.set_xlabel("generator speed, rpm")
        a.set_xlim(0, max(c["rpm"][-1] for c in curves) * 1.03)
    a_t.set_ylim(0, max(c["torque"][-1] for c in curves) * 1.15)
    a_e.set_ylim(0, 100)
    load = f"{resistances[0]:g} Ω load" if single else "load resistance compared"
    _suptitle(fig, f"{gen.name} as a generator, {load}")
    _layout(fig, head=0.4)
    _save(fig, path)


# ---- the two halves joined by the gear ratio --------------------------------------
def plot_matching(turbine, gen, R, N, eta, times, path):
    """Where the generator's torque line (seen through the gearbox) crosses the turbine
    curves at each time, and how close each crossing is to that curve's peak power."""
    curves = _turbine_lines(turbine, times)
    ops = [operating_point(turbine, c["t"], gen, R, N, eta) for c in curves]
    gen_name = f"generator + {R:.3g} Ω through {N:.3g}:1"
    fig, (a_t, a_p) = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True)
    for c in curves:
        a_t.plot(c["rpm"], c["torque"], color=c["color"])
        a_p.plot(c["rpm"], c["power"], color=c["color"])
    _speed_axes((a_t, a_p), turbine, curves)
    rpm = np.linspace(0, a_t.get_xlim()[1], 400)
    tq = referred_torque(gen, R, N, eta, rpm * RPM)
    keep = tq <= a_t.get_ylim()[1]            # end the line at the top of the panel
    if keep.sum() < 2:
        keep[:] = True
    a_t.plot(rpm[keep], tq[keep], color=SERIES[1])
    for c, op in zip(curves, ops):
        a_t.plot([op["rpm_turbine"]], [op["torque_turbine"]], color=c["color"], **DOT)
        a_p.plot([op["rpm_turbine"]], [op["p_turbine"]], color=c["color"], **DOT)
    _suptitle(fig, f"Turbine matched to {gen.name}")
    _legend_row(fig, _time_handles(curves) + [
        Line2D([], [], color=SERIES[1], label=gen_name),
        Line2D([], [], color=INK2, label="running point", **{**DOT, "ms": 8})])
    _layout(fig, head=0.75)
    x, y = rpm[keep][-1], tq[keep][-1]
    k, m = int(0.7 * keep.sum()), int(0.3 * keep.sum())
    _label(a_t, gen_name, [(x, y, -8, 5, "right", "bottom"), (x, y, -8, -5, "right", "top"),
                           (rpm[k], tq[k], 6, -6, "left", "top"), (rpm[m], tq[m], -6, 6, "right", "bottom"),
                           (rpm[m], tq[m], 0, 6, "left", "bottom")])
    for i in _spread(len(curves), 2 if len(curves) > 3 else 3):
        _label(a_t, f"{curves[i]['t']:g} s", _torque_spots(curves[i]))
    for i in _spread(len(curves)):
        x, y = ops[i]["rpm_turbine"], ops[i]["p_turbine"]
        _label(a_p, f"{100 * ops[i]['turbine_power_fraction']:.0f} % of peak", [
            (x, y, 0, 8, "center", "bottom"), (x, y, 9, 6, "left", "bottom"), (x, y, -9, 6, "right", "bottom")])
    _save(fig, path)


# ---- the 30 s run -----------------------------------------------------------------
def plot_timeseries(traces, gen, limits, path):
    """Generator speed, load voltage, current and load power against time, one panel each."""
    i_lim = min(limits.fuse, gen.i_cont * limits.i_overload)
    v_lim = gen.v_rated * limits.v_margin
    panels = [
        ("rpm_gen", "generator speed, rpm", "{:,.0f} rpm", None, ""),
        ("V", "load voltage, V", "{:.0f} V", v_lim,
         f"rated {v_lim:.0f} V" if limits.v_margin == 1 else f"limit {v_lim:.0f} V ({limits.v_margin:g} × rated)"),
        ("I", "current, A", "{:.1f} A", i_lim,
         f"fuse {i_lim:g} A" if i_lim == limits.fuse else f"continuous rating {i_lim:g} A"
         if limits.i_overload == 1 else f"limit {i_lim:g} A ({limits.i_overload:g} × continuous)"),
        ("P_load", "load power, W", "{:.0f} W", None, ""),
    ]
    t = traces["t"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    drawn = []  # reference lines that are close enough to the data to show without squashing it
    for a, (key, ylabel, fmt, ref, ref_name) in zip(axes.flat, panels):
        y = traces[key]
        top = max(float(y.max()), 1e-9)
        drawn.append(ref is not None and ref <= 2.5 * top)
        a.plot(t, y, color=SERIES[0])
        if drawn[-1]:
            a.axhline(ref, color=INK2, lw=1, ls=DASH)
        a.set_ylabel(ylabel)
        a.set_xlim(t[0], t[-1])
        a.set_ylim(0, 1.2 * max(top, ref if drawn[-1] else 0))
    for a in axes[-1]:
        a.set_xlabel("time, s")
    _suptitle(fig, f"{gen.name} through the run")
    _layout(fig, head=0.4)
    for a, (key, ylabel, fmt, ref, ref_name), has_ref in zip(axes.flat, panels, drawn):
        y = traces[key]
        k = int(np.argmax(y))
        a.plot([t[k]], [y[k]], color=SERIES[0], **DOT)
        side = [(t[k], y[k], 8, 7, "left", "bottom"), (t[k], y[k], -8, 7, "right", "bottom")]
        below = [(t[k], y[k], 0, -20, "center", "top")]  # when a reference line sits just over the peak
        _label(a, f"peak {fmt.format(y[k])} at {t[k]:.1f} s",
               (side if t[k] < t.mean() else side[::-1]) + below, must=True, pad=8)
        if has_ref:
            _label(a, ref_name, [(t[-1], ref, -4, 4, "right", "bottom"), (t[0], ref, 4, 4, "left", "bottom"),
                                 (t[-1], ref, -4, -4, "right", "top"), (t[0], ref, 4, -4, "left", "top")],
                   must=True, size=9, color=INK2, pad=4)
    _save(fig, path)


# ---- the search -------------------------------------------------------------------
def _edges(v):
    """Cell edges around log-spaced cell centres."""
    lv = np.log(np.asarray(v, float))
    mid = 0.5 * (lv[1:] + lv[:-1])
    return np.exp(np.concatenate(([2 * lv[0] - mid[0]], mid, [2 * lv[-1] - mid[-1]])))


def _log_axis(axis, lo, hi):
    """Plain-number ticks on a log axis that spans less than a few decades."""
    axis.set_major_locator(LogLocator(subs=(1, 2, 5) if hi / lo > 30 else (1, 1.5, 2, 3, 4, 5, 6, 8)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())


def _roomiest(mask):
    """Index of a cell of `mask` with the most room around it for a label (wide and short)."""
    while True:  # peel the region's rim off, 2 cells sideways and 1 up/down at a time, until nothing is left
        p = np.pad(mask, ((1, 1), (2, 2)))
        core = np.logical_and.reduce([p[1 + i:p.shape[0] - 1 + i, 2 + j:p.shape[1] - 2 + j]
                                      for i in (-1, 0, 1) for j in (-2, -1, 0, 1, 2)])
        if not core.any():
            break
        mask = core
    cells = np.argwhere(mask)
    return cells[np.argmin(((cells - cells.mean(axis=0)) ** 2).sum(axis=1))]


def plot_sweep_map(R, N, score, feasible, best, path, score_label="30 s energy, kJ"):
    """Score over gear ratio (x) and load resistance (y); best = (R_best, N_best, score_best).
    The white contour is 99 % of score_best, taken over feasible cells only."""
    R, N, score = np.asarray(R, float), np.asarray(N, float), np.asarray(score, float)
    feasible = np.asarray(feasible, bool)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    xe, ye = _edges(N), _edges(R)
    shown = np.ma.masked_where(~feasible, score)
    mesh = ax.pcolormesh(xe, ye, shown, cmap=SEQ, rasterized=True)
    if not feasible.all():
        with plt.rc_context({"hatch.color": "#c9c9c9", "hatch.linewidth": 0.8}):
            ax.pcolor(xe, ye, np.ma.masked_where(feasible, np.ones(score.shape)), hatch="////",
                      cmap=ListedColormap(["#efefef"]), lw=0)
    ring = []
    if shown.count() and shown.max() >= 0.99 * best[2] > shown.min():
        ring = ax.contour(N, R, shown, levels=[0.99 * best[2]], colors="white", linewidths=1.2).allsegs[0]
    ax.plot([best[1]], [best[0]], color=SERIES[1], **DOT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    _log_axis(ax.xaxis, xe[0], xe[-1])
    _log_axis(ax.yaxis, ye[0], ye[-1])
    ax.grid(False)
    ax.set_xlabel("gear ratio, turbine rpm / generator rpm")
    ax.set_ylabel("load resistance, Ω")
    ax.set_title(f"{score_label.split(',')[0]} across gear ratio and load resistance")
    bar = fig.colorbar(mesh, ax=ax, pad=0.03, aspect=28)
    bar.set_label(score_label)
    bar.outline.set_visible(False)
    _layout(fig)
    # labels sit on white boxes (ink on the dark end of the ramp is unreadable) and keep off the contour
    box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.92)
    leader = lambda gap: dict(arrowstyle="-", color="white", lw=1, shrinkA=0, shrinkB=gap)
    if not feasible.all():
        i, j = _roomiest(~feasible)
        ax.text(N[j], R[i], "outside limits", ha="center", va="center", fontsize=9.5, color=INK2, bbox=box)
    x, y = best[1], best[0]
    if len(ring):  # "within 1 %" goes at the end of the contour farthest from the best point
        seg = max(ring, key=len)
        ends = [(*seg[np.argmax(seg[:, 1])], 0, 14, "center", "bottom"),
                (*seg[np.argmin(seg[:, 1])], 0, -14, "center", "top"),
                (*seg[np.argmax(seg[:, 0])], 14, 0, "left", "center"),
                (*seg[np.argmin(seg[:, 0])], -14, 0, "right", "center")]
        ends.sort(key=lambda e: -np.hypot(*(ax.transData.transform(e[:2]) - ax.transData.transform((x, y)))))
        _label(ax, "within 1 %", ends, must=True, size=9, color=INK2, avoid=ring, pad=5, bbox=box,
               arrowprops=leader(1))
    spots = [(x, y, 14 * r * sx, 12 * r * sy, "left" if sx > 0 else "right", "bottom" if sy > 0 else "top")
             for r in (1, 2.5, 4) for sx, sy in ((1, 1), (-1, -1), (1, -1), (-1, 1))]  # near first, then on a leader
    value = f"{best[2]:,.0f}" if abs(best[2]) >= 100 else f"{best[2]:.3g}"
    _label(ax, f"best: {y:.3g} Ω, {x:.3g}:1,  {value} {score_label.split(',')[-1].strip()}", spots, must=True,
           avoid=ring, pad=5, bbox=box, arrowprops=leader(6))
    _save(fig, path)


def plot_losses(parts, path):
    """Horizontal bars of where the turbine shaft work went; parts = {label: joules}, first = scored."""
    names, kj = list(parts), np.array(list(parts.values()), float) / 1e3
    total = kj.sum()
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(names) + 1.5))
    ax.barh(names, kj, height=0.45, color=[SERIES[0]] + [MUTED] * (len(names) - 1))
    ax.set_axisbelow(True)
    for i, v in enumerate(kj):
        ax.annotate(f"{v:.2f} kJ  ·  {100 * v / total:.0f} %", (v, i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.3 * kj.max())
    ax.set_xlabel("energy over the run, kJ")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_title(f"Where the turbine's {total:.2f} kJ of shaft work goes")
    _layout(fig)
    _save(fig, path)


def plot_sweep_lines(cases, path, x_label="gear ratio, turbine rpm / generator rpm",
                     score_label="30 s energy, kJ"):
    """Score against one searched variable, one line per case, each case's best point marked.

    cases: list of dicts, best first: label, x (log-spaced values), score (display units),
    feasible (bool array). At most four are drawn, one per categorical hue."""
    cases = cases[:len(SERIES)]
    unit = score_label.split(",")[-1].strip()
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    outside = False
    for c, col in zip(cases, SERIES):
        x, y, ok = np.asarray(c["x"], float), np.asarray(c["score"], float), np.asarray(c["feasible"], bool)
        ax.plot(x, np.where(ok, y, np.nan), color=col)
        if (~ok).any():  # where a rating or the torque limit is broken: thin dotted
            outside = True
            ax.plot(x, np.where(ok, np.nan, y), color=col, lw=1.2, ls=(0, (1, 2)))
    lo, hi = float(cases[0]["x"][0]), float(cases[0]["x"][-1])
    ax.set_xscale("log")
    _log_axis(ax.xaxis, lo, hi)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.18 * max(float(np.max(c["score"])) for c in cases))
    ax.set_xlabel(x_label)
    ax.set_ylabel(score_label)
    _suptitle(fig, f"{score_label.split(',')[0][0].upper()}{score_label.split(',')[0][1:]} for each case")
    handles = [Line2D([], [], color=col, label=c["label"]) for c, col in zip(cases, SERIES)]
    if outside:
        handles.append(Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 2)), label="outside limits"))
    _legend_row(fig, handles)
    _layout(fig, head=0.75)
    for c, col in zip(cases, SERIES):
        x, y, ok = np.asarray(c["x"], float), np.asarray(c["score"], float), np.asarray(c["feasible"], bool)
        if not ok.any():
            continue
        k = int(np.argmax(np.where(ok, y, -np.inf)))
        ax.plot([x[k]], [y[k]], color=col, **DOT)
        _label(ax, f"{y[k]:.3g} {unit} at {x[k]:.3g}{':1' if x_label.startswith('gear') else ' Ω'}", [
            (x[k], y[k], 0, 9, "center", "bottom"), (x[k], y[k], 9, 6, "left", "bottom"),
            (x[k], y[k], -9, 6, "right", "bottom"), (x[k], y[k], 0, -10, "center", "top")])
    _save(fig, path)


# ---- comparing cases (motor, load resistor) -----------------------------------------
def _on_fill(color):
    """White or ink for text printed on a fill of `color`, by the fill's luminance."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.25 else INK


def plot_case_energy(cases, path, title="30 s energy into the load, each case at its best gear ratio"):
    """One horizontal bar per case, in the order given (best first). The first case takes the
    accent hue, the rest are muted. cases: dicts with label, energy [J] and N (gear ratio)."""
    kj = np.array([c["energy"] for c in cases]) / 1e3
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(cases) + 1.5))
    ax.barh([c["label"] for c in cases], kj, height=0.5, color=[SERIES[0]] + [MUTED] * (len(cases) - 1))
    ax.set_axisbelow(True)
    for i, c in enumerate(cases):
        ax.annotate(f"{kj[i]:.2f} kJ  ·  gear {c['N']:.1f}:1", (kj[i], i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.4 * kj.max())
    ax.set_xlabel("energy into the load over the run, kJ")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_title(title)
    _layout(fig)
    _save(fig, path)


def plot_case_split(cases, path, title="Where the turbine's shaft work goes"):
    """Stacked horizontal bars on one energy axis, one bar per case. cases: dicts with label and
    split = {part: joules}; every case has the same parts in the same order (at most four)."""
    parts = list(cases[0]["split"])[:len(SERIES)]
    names = [c["label"] for c in cases]
    fig, ax = plt.subplots(figsize=(9.5, 0.62 * len(cases) + 2.1))
    left = np.zeros(len(cases))
    drawn = []
    for part, col in zip(parts, SERIES):
        v = np.array([c["split"][part] for c in cases]) / 1e3
        drawn.append((ax.barh(names, v, left=left, height=0.5, color=col, edgecolor="white", linewidth=2), v, col))
        left = left + v
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.16 * left.max())
    ax.set_xlabel("energy over the run, kJ")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    _suptitle(fig, title)
    _legend_row(fig, [Patch(color=col, label=part) for part, col in zip(parts, SERIES)])
    _layout(fig, head=0.75)
    rend = fig.canvas.get_renderer()
    for rects, v, col in drawn:  # a value goes on its segment only where it fits
        for rect, val in zip(rects, v):
            t = ax.text(rect.get_x() + rect.get_width() / 2, rect.get_y() + rect.get_height() / 2,
                        f"{val:.2f}", ha="center", va="center", fontsize=9, color=_on_fill(col))
            if t.get_window_extent(rend).width + 12 > rect.get_window_extent(rend).width:
                t.remove()
    for i, total in enumerate(left):
        ax.annotate(f"{total:.2f} kJ total", (total, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=INK)
    _save(fig, path)


def plot_case_power(cases, path, title="Power into the load through the run"):
    """Load power against time, one line per case (at most four), each labelled with its value
    at the end of the run. cases: dicts with label, t [s] and p_load [W]."""
    cases = cases[:len(SERIES)]
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for c, col in zip(cases, SERIES):
        ax.plot(c["t"], c["p_load"], color=col)
    t = np.asarray(cases[0]["t"], float)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, 1.18 * max(float(np.max(c["p_load"])) for c in cases))
    ax.set_xlabel("time, s")
    ax.set_ylabel("load power, W")
    _suptitle(fig, title)
    _legend_row(fig, [Line2D([], [], color=col, label=c["label"]) for c, col in zip(cases, SERIES)])
    _layout(fig, head=0.75)
    for c in cases:
        x, y = float(c["t"][-1]), float(c["p_load"][-1])
        _label(ax, f"{y:.0f} W", [(x, y, -6, 6, "right", "bottom"), (x, y, -6, -7, "right", "top")])
    _save(fig, path)
