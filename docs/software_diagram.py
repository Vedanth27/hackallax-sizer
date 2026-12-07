"""Draw the one-slide diagram of how the sizer and its two optimizers work.

    .venv/Scripts/python docs/software_diagram.py

Writes docs/software_diagram.png (16:9). The numbers on it are read from config.yaml,
search.yaml, results/<run.name>/summary.json (turbine side) and
generator_sizer/runs/turbine_map/summary.json (generator side), so re-run it after a new design.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2 = "#191919", "#666666"
STAGE = ("#eaf2fd", "#257de0")      # fill, edge: the three model stages
OPTIMIZER = ("#fef0e8", "#f47230")  # the two optimizers
FILE = ("#f3f4f6", "#b9bfc8")       # input files and results
W, H = 160.0, 90.0                  # drawing units (12 per inch)
plt.rcParams.update({"font.family": "DejaVu Sans"})


def load():
    def read(*parts):
        with open(os.path.join(REPO, *parts), encoding="utf-8") as fh:
            return yaml.safe_load(fh) if parts[-1].endswith(".yaml") else json.load(fh)
    cfg = read("config.yaml")
    return (cfg, read("search.yaml"), read(cfg["run"]["output_dir"], cfg["run"]["name"], "summary.json"),
            read("generator_sizer", "runs", "turbine_map", "summary.json"))


def box(ax, x, y, w, h, kind, title, groups, sub=""):
    """Rounded box with a bold title, an optional grey sub-line and groups of body lines."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=kind[0],
                                ec=kind[1], lw=1.6))
    top = y + h - 2.4
    ax.text(x + 2.2, top, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
    top -= 3.6
    if sub:
        ax.text(x + 2.2, top, sub, fontsize=9.5, color=INK2, va="top")
        top -= 3.2
    for lines in groups:
        ax.text(x + 2.2, top, "\n".join(lines), fontsize=10, color=INK, va="top", linespacing=1.35)
        top -= 2.55 * len(lines) + 1.1


def arrow(ax, a, b, label="", side="right", color=INK2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color,
                                 shrinkA=0, shrinkB=0))
    if label:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if a[1] == b[1]:   # horizontal: label under the arrow
            ax.text(mx, my - 1.6, label, fontsize=9, color=INK2, ha="center", va="top", linespacing=1.3)
        else:              # vertical: label beside the arrow
            ax.text(mx + (1.4 if side == "right" else -1.4), my, label, fontsize=9, color=INK2,
                    ha="left" if side == "right" else "right", va="center")


def main():
    cfg, search, turb, gen = load()
    lim = cfg["drivetrain"]["limits"]
    n_vars = len(search["parameters"])
    gen_name = gen["design"]["generator"].split(" (")[0]

    fig = plt.figure(figsize=(W / 12, H / 12))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(3, 86.5, "How the sizer finds the design", fontsize=19, fontweight="bold", color=INK, va="center")

    xs, bw = (3.0, 60.0, 117.0), 40.0           # the three columns
    mid = [x + bw / 2 for x in xs]

    # inputs
    box(ax, 3, 72, 154, 8.6, FILE, "config.yaml",
        [["every input in one file: tanks, 125 psig regulator, hose, nozzle, turbine geometry, motors, limits"]])
    for m in mid:
        arrow(ax, (m, 72), (m, 66.4))

    # the three stages
    box(ax, xs[0], 46, bw, 20, STAGE, "1  Air supply",
        [["Tank blows down through the", "regulator, hose and nozzle",
          f"for {cfg['run']['duration_s']:g} s"]], sub="FullFlow, real-gas air")
    box(ax, xs[1], 46, bw, 20, STAGE, "2  Turbine",
        [["Sizes nozzle, rotor and blades;", "checks print and strength limits;", "gives torque at any speed"]],
        sub="RocketTurbines meanline, Traupel losses")
    box(ax, xs[2], 46, bw, 20, STAGE, "3  Generator and load",
        [["Spin-up, gearbox, bench-measured", "DC motor, load resistor;", "score = V² / R"]],
        sub="gensizer")
    arrow(ax, (xs[0] + bw, 58), (xs[1], 58), "nozzle pressure,\ntemperature, flow\nat 10 Hz")
    arrow(ax, (xs[1] + bw, 58), (xs[2], 58), "torque vs speed\nat 10 Hz\n(turbine map)")

    # the two optimizers, each looping with its stage
    box(ax, xs[1], 16, bw, 22, OPTIMIZER, "Turbine optimizer",
        [[f"Differential evolution over {n_vars}", "design variables: speed, diameter,", "blade height, nozzles, blades ..."],
         ["Goal: most shaft energy in the run.", "Breaking a limit is penalised."]])
    box(ax, xs[2], 16, bw, 22, OPTIMIZER, "Generator-side optimizer",
        [["Gear-ratio search for each motor", "and each allowed resistor"],
         ["Goal: most energy into the load,", f"inside {lim['coupling_torque_nm']:g} N·m, {lim['fuse_a']:g} A, rated",
          f"voltage and {lim['turbine_max_rpm']:,.0f} rpm."]])
    for m in mid[1:]:
        arrow(ax, (m - 7, 38), (m - 7, 46), "design to try", side="left", color=OPTIMIZER[1])
        arrow(ax, (m + 7, 46), (m + 7, 38), "energy", color=OPTIMIZER[1])

    box(ax, xs[0], 21, bw, 12, FILE, "search.yaml", [["the allowed range of every", "design variable"]])
    arrow(ax, (xs[0] + bw, 27), (xs[1], 27))

    # results
    box(ax, xs[1], 2.5, bw, 9.5, FILE, f"{turb['energy_kJ']:.2f} kJ at the turbine shaft",
        [[f"{turb['D_tip_mm']:.0f} mm rotor, {turb['design_rpm']:,.0f} rpm, CAD files"]])
    box(ax, xs[2], 2.5, bw, 9.5, FILE, f"{gen['result']['energy_30s_J'] / 1e3:.2f} kJ into the load",
        [[f"{gen_name}, {gen['design']['resistance_ohm']:g} Ω, gear {gen['design']['gear_ratio']:.2f}:1"]])
    for m in mid[1:]:
        arrow(ax, (m, 16), (m, 12.4))

    out = os.path.join(REPO, "docs", "software_diagram.png")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
