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
- **The supply-line effective area is an estimate** (5 mm, Cd 0.8). Measure it, or get the quick-disconnect Cv, as soon as possible.
- **The `pmdc_placeholder` generator constants are guesses.** Use `fixed_speed` for turbine-only optimisation.
- **Icing risk.** The nozzle exit static temperature reaches about 130–150 K, and shop air is wet.
- PYroMat is pinned below 3 because 3.x uses Python 3.12-only syntax.
