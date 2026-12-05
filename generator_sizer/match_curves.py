"""Solve each half on its own, then join them with the gear ratio.
Run:  python match_curves.py

Turbine half: placeholder (ASSUMED performance) until the turbo lead's curves arrive.
"""
import numpy as np

from gensizer import (BALDOR_1HP, BALDOR_2HP, RPM, best_electrical, match, operating_point,
                      simulate, turbine_curves)
from placeholder_turbine import placeholder_turbine

turbine = placeholder_turbine()
ETA_GB = 0.92

print("TURBINE HALF (ASSUMED): peak shaft power and the speed it happens at")
for t in (0, 10, 20, 30):
    c = turbine_curves(turbine, t)
    print(f"  t = {t:2d} s   peak {c['p_peak']:4.0f} W at {c['omega_peak'] / RPM:5.0f} rpm"
          f"   (stall {c['torque'][0]:.2f} N m)")

for gen in (BALDOR_1HP, BALDOR_2HP):
    print(f"\nGENERATOR HALF: {gen.name}")
    for p in (100, 200, 300, 400):
        b = gen.best_speed(p)
        print(f"  {p:3d} W shaft -> best at {b['omega'] / RPM:5.0f} rpm, R = {b['R']:5.1f} ohm, "
              f"{b['V']:3.0f} V {b['I']:.1f} A, efficiency {100 * b['efficiency']:.1f} %")

    print("  JOINED BY THE GEAR RATIO (design instant -> gear, R -> 30 s result)")
    print("   design t   gear     R    E no-inertia   E with inertia")
    for t in (0, 5, 10, 15, 20, 30):
        m = match(turbine, t, gen, ETA_GB)
        e0 = float(simulate(turbine, gen, m["R"], m["N"], inertia_scale=0.0, dt=0.01).energy)
        e1 = float(simulate(turbine, gen, m["R"], m["N"], dt=0.01).energy)
        print(f"   {t:5d} s  {m['N']:5.2f}  {m['R']:5.1f}     {e0 / 1e3:.2f} kJ        {e1 / 1e3:.2f} kJ")
    for label, scale in (("no inertia", 0.0), ("with inertia", 1.0)):
        d = best_electrical(turbine, generators=[gen], inertia_scale=scale, robust_scales=()).best
        print(f"   full search, {label:12s}: gear {d.N:.2f}, R {d.R:.1f}, {d.energy / 1e3:.2f} kJ")

print("\nOPERATING POINT through the run (1 hp, matched at t = 10 s)")
m = match(turbine, 10, BALDOR_1HP, ETA_GB)
for t in (0, 10, 20, 30):
    op = operating_point(turbine, t, BALDOR_1HP, m["R"], m["N"], ETA_GB)
    print(f"  t = {t:2d} s  turbine {op['rpm_turbine']:5.0f} rpm at {100 * op['turbine_power_fraction']:5.1f} % of its "
          f"peak power, generator {op['rpm_gen']:4.0f} rpm at {100 * op['efficiency_gen']:.1f} %, "
          f"load {op['p_load']:.0f} W")
