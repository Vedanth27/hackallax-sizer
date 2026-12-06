# hackallax-sizer

Sizes an air-powered turbine and generator to get the most electrical energy out of a 30 s blowdown from shop-air tanks.

```
config.yaml ──► fluids (FullFlow) ──► turbine (RocketTurbines) ──► drivetrain (gearbox + generator) ──► score
               tank blowdown          meanline sizing +             spin-up, load matching
               supply line, nozzles   off-design torque map         electrical energy
```

## Setup

Requires Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # or source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```
python run.py                                   # one case from config.yaml
python run.py --search                          # optimise over the ranges in search.yaml for max shaft energy
python run.py --set turbine.rpm=25000 --set turbine.mean_diameter_mm=60
python run.py results/<name>/best_config.yaml   # re-run the best design found by --search
python run.py my_variant.yaml
```

Each run writes `results/<run.name>/summary.json` and `case.png` (blowdown, power traces and the torque-speed map).

## Supply line: two models

Set `fluids.supply_line.model`:

- **`cda`**: the hose, quick-disconnect and fittings lumped into one compressible orifice with a combined effective area (CdA). Get CdA from a tank blowdown test (below).
- **`hose`**: a 0-D physical model built from the hose segments (length, ID, roughness) and fittings (K or Cv) in config. It uses adiabatic compressible flow with friction (Fanno), including choking. Fitting losses are folded in as equivalent friction length, referred to the smallest bore.

### Fitting CdA from tank blowdown data

1. Put the CSV at `data/tank_blowdown.csv` (or point `test_data.blowdown.csv` at it).
2. Set the column names, units, tank count and temperatures under `test_data.blowdown`.
3. Run `python fit_cda.py`, or `python fit_cda.py --write` to also write the fitted `cda_mm2` into config.yaml.

The fit finds the valve-opening time, resamples the data to 10 Hz, and least-squares fits CdA plus tank wall h·A (and a small time offset) with a tank energy-balance model. It then replays the test through the FullFlow `cda` and `hose` models and reports:
- how well each model matches the data;
- the hose model's equivalent CdA;
- how much extra fitting K the hose model needs to match the test.

Output: `results/cda_fit/cda_fit.png` and `summary.json`.

## Conventions

- **All time series passed between stages are on one 10 Hz grid** (`run.sample_rate_hz`): t = 0, 0.1, …, 30.0 s. The pipeline checks this at every hand-off.
- **Air is a real gas** (`fluids.gas_model: real`, CoolProp's reference equation of state for air, valid down to 60 K).
  - thermoprop's `IdealGas('air')` uses PYroMat's curve fit, which only covers 200–6000 K; the tank gas and turbine exit go colder than that.
  - Real-gas effects are large in the cold, high-pressure tank: at 16.5 bar and 150 K, cp is 20% higher and Z = 0.89. A perfect gas overpredicts the turbine's isentropic enthalpy drop by about 1%.
  - The fluids stage outputs the real-gas isentropic enthalpy drop at each 10 Hz sample. The turbine uses it for spouting velocity, and RocketTurbines (a perfect-gas code) gets an effective Cp chosen to reproduce that drop exactly at the design point.
  - The orifice and nozzle mass-flow equations are still ideal-gas, with γ = 1.4 (under 1% effect).

## Inputs

**Everything lives in [config.yaml](config.yaml).** Units are in the key names. The values in each section define one design. Any key can be overridden with `--set`.

## Turbine side vs generator side

The **turbine side** (this pipeline) ends at the turbine performance map: torque and power vs rpm at every 10 Hz sample. Every run writes:
- `turbine_map.csv`
- `turbine_torque_lines.csv`
- `turbine_map_meta.json`

A single run also writes:
- `performance.txt` / `performance.json`: the full performance report (operating point, efficiencies, station 0/1/2 thermodynamics, Traupel loss breakdown, geometry including the C-D nozzle, run-integrated energies, torque-speed lines, limit checks);
- `blades.png`: stator nozzle + rotor blade drawing (cascade at mean diameter, front view, meridional view, velocity triangles);
- `case.png`: blowdown, shaft power and map plots.
- `cad_geometry.json`, `rotor_blade_profile.csv`, `rotor_camber_line.csv`, `nozzle_profile.csv`: CAD hand-off files. **See [docs/CAD_REFERENCE.md](docs/CAD_REFERENCE.md)** for definitions and how to model the rotor and nozzle.

The **generator side** reads those files and chooses the gear ratio, generator and load. See [sizer/drivetrain/README.md](sizer/drivetrain/README.md).

The regulator is fixed at **125 psig** (a rule), so it is not a design variable.

## Design search

**All search ranges live in [search.yaml](search.yaml)** (`python run.py --search [file]`). Anything not listed there is taken from config.yaml; comment a line out to freeze that variable. The goal is the **most turbine shaft energy over the run** for `turbine.objective`:
- `design_rpm` (default): energy with the shaft held at the design rpm, the speed RocketTurbines actually analysed;
- `best_constant_rpm`: energy at the best single constant shaft speed (relies on the linear off-design model far from design);
- `max_power_tracking`: the upper bound.

How it searches (one global optimisation, about 5 min on 20 cores):
- **Blowdown grid.** Blowdown-side variables (`fluids.*`, `ambient.*`, `run.*`, e.g. total nozzle throat area) need a FullFlow run each (~5–10 s). Their grid is run once in parallel and **cached** in `results/.cache` (keyed on the fluids inputs and the fluids model source), so repeat searches and single runs skip it.
- **One differential-evolution run over every parameter at once.** Continuous blowdown variables stay continuous: their trace is interpolated between neighbouring grid blowdowns. The best design is re-run with an exact blowdown at the end.
- **Time budget.** `optimizer.time_limit_s` (default 270 s) stops the search; progress bars show generations, best energy and evaluations.
- **Penalties.** Designs breaking `turbine.limits` are penalised (score / (1.25 + 10·violation)). Designs RocketTurbines can't build score zero.
- **Nozzle type** (`turbine.blades.nozzle_type`): `converging` (baseline) is a plain choked nozzle. Its jet leaves at sonic speed above ambient pressure and finishes expanding outside, worth about 9% less jet energy at 7 bar. The meanline is run at the equivalent inlet pressure that gives the same jet velocity v_eff = v* + (p* − p_amb)/(ρ*v*); efficiency still uses the real available energy. `cd` is a converging-diverging nozzle expanded to ambient.
- **Buildability limits** (`turbine.limits`): tip speed, tip diameter, min blade height, min nozzle throat dimension and max nozzle angle (80° from axial). The nozzle throat check uses the nozzle the meanline implies: with `blades.nozzle_shape: slot` the throat width is total_throat_area / (nozzle_count × blade_height).

**Outputs:**
- `search.csv`: every evaluated design, best first;
- `best_config.yaml`: a full config of the best design, runnable directly;
- the performance report, `blades.png`, `case.png` and the turbine map files for the best design.

Spec formats: `{min, max}`, `{min, max, integer: true}`, `{values: [...]}`. A blowdown-side `{min, max}` also takes `n`, the number of grid points.

## Layout

| path | owner | what it does |
|---|---|---|
| [sizer/interfaces.py](sizer/interfaces.py) | shared | the data passed between stages (`FluidsTrace`, `TurbineDesign`, `TurbineShaftModel`, `DrivetrainResult`) |
| [sizer/fluids/](sizer/fluids/) | fluids | FullFlow transient: tank volume (with wall heat transfer), then the supply line as a compressible orifice, then the turbine nozzles as an isentropic C-D nozzle |
| [sizer/turbine/](sizer/turbine/) | turbine | RocketTurbines `Turbine1D` sizing at the design-point time, plus an off-design torque(t, rpm) model |
| [sizer/drivetrain/](sizer/drivetrain/) | drivetrain | gearbox + generator + load. Plug-in by `drivetrain.model`; see its [README](sizer/drivetrain/README.md) |
| [sizer/pipeline.py](sizer/pipeline.py) | shared | chains the stages and caches the blowdown |
| [sizer/search.py](sizer/search.py) | shared | design search: blowdown grid plus parallel differential evolution |
| [sizer/report.py](sizer/report.py) | turbine | full performance report for one design |
| [sizer/turbine/blading.py](sizer/turbine/blading.py) | turbine | blade/nozzle geometry and the blades.png drawing |

## Modelling notes and caveats

- **Turbine sizing is inverse design.** `Turbine1D` takes shaft power and returns exit pressure. We root-find shaft power until the exit static pressure equals ambient, with blade speed set by `rpm` and `mean_diameter_mm`.
- **Off-design uses the impulse Euler work equation**, `w = K·u·(c_u1 − u)`, with K calibrated to match RocketTurbines at the design point. It does not capture losses that scale differently with speed (disk friction grows roughly with u³). Treat results far from design rpm as approximate.
- **The blowdown sees only the total nozzle throat area** (`fluids.nozzles.total_throat_area_mm2`) against the supply-line restriction. The nozzle count is a turbine choice (`turbine.nozzle_count`).
- **Blade height is set by `turbine.blade_height_over_diameter`.** The flow coefficient is derived from it, which keeps the optimiser out of impossible geometry. Set `turbine.flow_coefficient` to a number to fix it directly instead.
- **Generator constants:** the 2 hp and 1 hp Baldors are bench-measured (datasheet versions are kept as `*_datasheet`); the Pittmans are datasheet values. Run the generator side in the pipeline with `--set drivetrain.model=gensizer`.
- **Icing risk.** The nozzle exit static temperature reaches about 130–150 K, and shop air is wet.
- PYroMat is pinned below 3 because 3.x uses Python 3.12-only syntax.
