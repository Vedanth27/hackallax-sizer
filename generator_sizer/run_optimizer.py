"""Size the electrical side for a turbine. Run:  python run_optimizer.py

Uses the placeholder turbine (ASSUMED performance) until the turbine sizer
delivers a real one; replace `turbine` below with a LinearTurbine or MapTurbine.
"""
import time

from gensizer import RPM, best_electrical, evaluate, CATALOG
from placeholder_turbine import placeholder_turbine

J_TURBINE = 3e-3  # ASSUMED rotor inertia, kg m^2

turbine = placeholder_turbine(J=J_TURBINE)
print(f"turbine (ASSUMED): stall {turbine.stall[0]:.2f} N m, free {turbine.free[0] / RPM:.0f} rpm "
      f"at t=0; J = {turbine.J * 1e3:.1f} g m^2\n")

t0 = time.time()
report = best_electrical(turbine)
print(report.summary())
print(f"\n({time.time() - t0:.1f} s for {len(CATALOG)} generators)\n")

best = report.best
gen = next(g for g in CATALOG if g.name == best.generator)
quasi, _ = evaluate(turbine, gen, best.R, best.N, inertia_scale=0.0)
print(f"best: {best.generator}, R = {best.R:.1f} ohm, gear {best.N:.2f}:1")
print(f"  scored energy      {best.energy / 1e3:.2f} kJ  (no-inertia model says {quasi.energy / 1e3:.2f} kJ)")
print(f"  left in the rotor  {best.ke_end / 1e3:.2f} kJ at 30 s, never scored")
loss = best.losses
print(f"  turbine work {loss['turbine_work'] / 1e3:.2f} kJ -> gearbox {loss['gearbox'] / 1e3:.2f}, "
      f"no-load {loss['no_load'] / 1e3:.2f}, brush {loss['brush'] / 1e3:.2f}, "
      f"copper {loss['copper'] / 1e3:.2f} kJ")
