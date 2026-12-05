"""Render every figure in gensizer.plots with the placeholder turbine, into curves/demo/.

Run:  python tests/demo_plots.py     then open the PNGs and look at them.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from gensizer import BALDOR_1HP, Drivetrain, Limits, simulate  # noqa: E402
from gensizer import plots  # noqa: E402
from placeholder_turbine import placeholder_turbine  # noqa: E402

OUT = os.path.join(HERE, "..", "curves", "demo")
NOTE = "Demo render. Turbine curves are the ASSUMED placeholder, not test data."
TIMES = [0, 10, 20, 30]
R0, N0, ETA = 9.2, 5.62, 0.92


def main():
    os.makedirs(OUT, exist_ok=True)
    out = lambda name: os.path.join(OUT, name)
    turbine, gen, dtr = placeholder_turbine(), BALDOR_1HP, Drivetrain(eta=ETA)

    plots.plot_turbine_curves(turbine, TIMES, out("turbine_curves.png"), NOTE)
    plots.plot_generator_curves(gen, [5, 10, 20], out("generator_curves.png"))
    plots.plot_matching(turbine, gen, R0, N0, ETA, TIMES, out("matching.png"), NOTE)

    run = simulate(turbine, gen, R0, N0, dtr, traces=True, dt=0.005)
    plots.plot_timeseries(run.traces, gen, Limits(), out("timeseries.png"), NOTE)
    plots.plot_losses({"Load (scored)": float(run.energy), "Left in rotor": float(run.ke_end),
                       "Gearbox": float(run.e_gearbox), "Generator friction": float(run.e_noload),
                       "Brushes": float(run.e_brush), "Winding": float(run.e_copper)},
                      out("losses.png"), NOTE)

    R, N = np.geomspace(3, 30, 24), np.geomspace(3, 12, 24)
    res = simulate(turbine, gen, R[:, None], N[None, :], dtr, dt=0.01)
    score = res.energy / 1e3
    feasible = np.ones(score.shape, bool)
    feasible[(R[:, None] < 7) & (N[None, :] > 7 + R[:, None] / 2)] = False  # FAKE corner, to exercise that branch
    i, j = np.unravel_index(np.argmax(np.where(feasible, score, -np.inf)), score.shape)
    plots.plot_sweep_map(R, N, score, feasible, (R[i], N[j], score[i, j]), out("sweep_map.png"),
                         note=NOTE + " The 'outside limits' corner is FAKE.")
    print("wrote", ", ".join(sorted(os.listdir(OUT))), "to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
