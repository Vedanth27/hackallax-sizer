# Dynamic generator sizer: architecture (draft for review)

Goal: given the turbine the turbomachinery lead designs, find the electrical operating point
(generator, gear ratio, realizable load resistor) that maximizes 30 s scored energy
E = ∫ V²/R_L dt, subject to the 12 N·m generator-input limit and part ratings.
Peak 1 s power is reported and used only as a tie-break.

## 1. Why dynamic

The current model (`model.py`) is quasi-steady: at each 0.1 s step it jumps to the
torque-balance speed. That ignores three things that now matter:

- **Spin-up.** Turbine inertia referred to the generator is J_t·N². At N ≈ 10 and a few
  g·m² of turbine that is 0.3+ kg·m², i.e. seconds of spin-up inside a 30 s window,
  and kinetic energy left in the rotor at t = 30 s is never scored.
- **Start-up torque.** The 12 N·m limit is set by the transient, not by running (3.8 N·m).
- **Speed-dependent air flow.** If the turbine's swallowing capacity depends on rpm,
  the flow, hose drop and turbine torque must be solved together each step.

## 2. Modules (Python package `gensizer/` in generator_sizer)

| Module | Responsibility | Key outputs |
|---|---|---|
| `supply.py` | Tank (mass + temperature), 25 ft hose (isothermal Fanno + K), QD orifice. One model replaces the two current ones. Precomputes a table p_inlet(p_tank, T_tank, CdA_turbine) for speed. | ṁ, p_in, T_in |
| `turbine.py` | **Interface only** plus adapters: `CsvMapTurbine` (map file), `LinearTurbine` (current placeholder), `PythonTurbine` (wraps the teammate's code). | τ_turb(p_in,T_in,ω_t), CdA(p_in,ω_t) |
| `drivetrain.py` | Gear ratio N, efficiency (constant + optional drag), inertias, optional coupling stiffness k and damping c. | referred torque and inertia |
| `generator.py` | Brushed PM DC machine: E = Ke·ω, I = (E − V_brush)/(R_w + R_L), τ = Kt·I + τ_nl(ω). Catalog in `data/generators.yaml` (Baldor 1 hp, 2 hp, both Pittmans). Inductance ignored (L/R ≈ ms). | V, I, τ_gen, losses |
| `loadbank.py` | Enumerates every series/parallel combination of the 12 bank resistors (6×1, 4×10, 2×33 Ω) to a set of realizable R values, each with its worst per-resistor power. | list of (R, wiring, P_max per resistor) |
| `sim.py` | Builds the ODE, integrates 0–30 s (`solve_ivp`, events for valve opening and limits), returns time series + loss breakdown. | traces, E30, peak 1 s, margins |
| `optimize.py` | Search over design variables with constraints (section 5). | ranked table of candidates |
| `report.py` | Regenerates the figures and `results.json` (reuses current make_figures/build_page). | figs, overview.html |

## 3. Data contract with the turbine sizer

Everything SI and on the **turbine shaft** (before the gearbox). The turbine sizer delivers
either a Python object or a CSV map; both go through the same interface:

```python
class Turbine(Protocol):
    J: float                       # rotor inertia, kg·m² (turbine side, incl. hub)
    omega_max: float               # burst / bearing limit, rad/s
    def torque(self, p_in, T_in, omega) -> float   # shaft torque, N·m (≥ 0)
    def cda(self, p_in, omega) -> float            # effective flow area Cd·A, m² (for ṁ)
    params: dict                   # the turbine sizer's own design variables (optional)
```

CSV form (`turbine_map.csv`): columns `p_in_psig, rpm, torque_Nm, mdot_gps`, a grid of at
least 3 pressures (e.g. 120, 80, 40 psig) × ~10 speeds from stall to free run. ṁ is
converted to an effective Cd·A inside the adapter. If the turbine sizer can only give
stall torque, free speed and ṁ at each pressure, the adapter fits a straight line.

What the electrical side gives back: the chosen gear ratio, R_L, the generator torque–speed
curve at that R_L, and the turbine-side operating trajectory (rpm, p_in vs t), so the
turbine lead can check where the blades actually run.

## 4. States and integration

Rigid shaft (default), all referred to the generator shaft:

| State | Equation |
|---|---|
| m_tank | dm/dt = −ṁ |
| T_tank | adiabatic-with-wall-heat: dT/dt from tank energy balance, with a heat-transfer coefficient h·A (h = 0 adiabatic, large → isothermal; calibrate later) |
| ω (gen shaft) | (J_gen + J_gb + J_t·N²)·dω/dt = η_gb·N·τ_turb(p_in, T_in, N·ω) − τ_gen(ω, R_L) |

Each step: (m, T) → p_tank → algebraic solve of hose/QD/turbine flow at current ω
(table lookup, so no nested bisection in the RHS) → τ_turb → dω/dt.
Hose volume (~0.25 L) fills in milliseconds, so the hose stays algebraic.

Optional two-mass mode for the torque check: states ω_t, ω_g, coupling twist θ;
τ_coupling = k·θ + c·(ω_t/N − ω_g). Used to get the real start-up peak at the spline,
which the rigid model can only bound.

Valve opening: inlet pressure ramps over t_open (default 0.2 s, parameter) because the
judges open the line by hand. Scoring window t = 0–30 s from valve open.

Outputs per run: E30, best 1 s power, kinetic energy left at 30 s, peak coupling torque,
peak V, I, rpm, per-resistor energy, and a loss breakdown (air → turbine → gearbox →
no-load → brush → copper → load).

## 5. Optimizer

Design variables:

- generator ∈ catalog (discrete, 2–4 options)
- R_L ∈ realizable bank values (discrete, from `loadbank.py`, ~50 distinct values in 2–60 Ω)
- gear ratio N (continuous, then snapped to buildable tooth counts or belt ratios)
- optional, when the turbine sizer exposes them: turbine nozzle Cd·A and its own parameters

Constraints (hard): peak coupling torque ≤ 12 N·m including start-up; V ≤ generator
rated voltage (or a set overvoltage margin); I ≤ fuse rating; rpm ≤ generator and turbine
limits; each resistor ≤ its power rating; gearbox torque rating.

Method: brute force is cheap. A 30 s run at ms resolution is ~50 ms, so enumerate
generators × R_L, golden-section on N for each, keep the feasible best. About 4 × 50 × 20
= 4,000 runs, a few minutes on a laptop. A robustness pass then re-runs the top 5 with
±20 % turbine torque and ±hose loss, and we pick the design whose energy degrades least
(this is also the Best Engineering story).

Co-design mode: the turbine sizer's own optimizer calls `gensizer.best_electrical(turbine)`
as its inner loop and gets back the score for each turbine candidate, so the team
optimizes scored electrical energy instead of shaft power.

## 6. Validation

- Quasi-steady limit (J → 0) must reproduce the current model's 5.4 kJ / 280 W.
- Generator as dynamometer: the bench spin test (V across a known R) gives Ke, R_w, τ_nl.
- Once we test the real tank: one blowdown with a pressure gauge calibrates hose loss and
  the tank heat-transfer coefficient.

## 7. Repo layout

```
generator_sizer/
  gensizer/  supply.py turbine.py drivetrain.py generator.py loadbank.py sim.py optimize.py report.py
  data/      generators.yaml  supply.yaml  turbine_map.csv
  tests/     test_loadbank.py  test_quasisteady_limit.py  test_energy_balance.py
  scripts/   run_optimizer.py  make_figures.py  build_page.py
  README.md  ARCHITECTURE.md
```
The current scripts (air.py, model.py, make_figures.py, build_page.py) move into the
package or `scripts/`; nothing is deleted until the new core matches their results.
