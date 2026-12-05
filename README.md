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
python run.py --sweep                           # grid over the `sweep:` section -> results/<name>/sweep.csv
python run.py --set turbine.rpm=25000 --set fluids.tanks.count=2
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
- **Air is a calorically perfect gas by default** (`fluids.gas_model: perfect`). thermoprop/PYroMat air is only valid at 200 K and above, and the tank gas and nozzle flow go colder than that.

## Inputs

**Everything lives in [config.yaml](config.yaml).** Units are in the key names. Any key can be overridden with `--set` or swept by adding it under `sweep:`, using a list of values or `{linspace: [start, stop, n]}`.

## Layout

| path | owner | what it does |
|---|---|---|
| [sizer/interfaces.py](sizer/interfaces.py) | shared | the data passed between stages (`FluidsTrace`, `TurbineDesign`, `TurbineShaftModel`, `DrivetrainResult`) |
| [sizer/fluids/](sizer/fluids/) | fluids | FullFlow transient: tank volume (with wall heat transfer), then the supply line as a compressible orifice, then the turbine nozzles as an isentropic C-D nozzle |
| [sizer/turbine/](sizer/turbine/) | turbine | RocketTurbines `Turbine1D` sizing at the design-point time, plus an off-design torque(t, rpm) model |
| [sizer/drivetrain/](sizer/drivetrain/) | drivetrain | gearbox + generator + load. Plug-in by `drivetrain.model`; see its [README](sizer/drivetrain/README.md) |
| [sizer/pipeline.py](sizer/pipeline.py) | shared | chains the stages and caches the blowdown across sweep points |
| [sizer/sweep.py](sizer/sweep.py) | shared | full-factorial sweep over any config keys |

## Modelling notes and caveats

- **Turbine sizing is inverse design.** `Turbine1D` takes shaft power and returns exit pressure. We root-find shaft power until the exit static pressure equals ambient, with blade speed set by `rpm` and `mean_diameter_mm`.
- **Off-design uses the impulse Euler work equation**, `w = K·u·(c_u1 − u)`, with K calibrated to match RocketTurbines at the design point. It does not capture losses that scale differently with speed (disk friction grows roughly with u³). Treat results far from design rpm as approximate.
- **The blowdown is the turbine nozzle throat area vs the supply-line restriction.** Sweep `fluids.nozzles.throat_diameter_mm`; this choice sets the pressure-vs-flow trade.
- **The `pmdc_placeholder` generator constants are guesses.** Use `fixed_speed` for turbine-only optimisation.
- **Icing risk.** The nozzle exit static temperature reaches about 130–150 K, and shop air is wet.
- PYroMat is pinned below 3 because 3.x uses Python 3.12-only syntax.
