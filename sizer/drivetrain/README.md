# Generator side (gearbox + generator + load)

The turbine and generator are designed separately:

- **Turbine side** (`python run.py` or `python run.py --search`) designs the turbine and exports its **performance map**: shaft torque and power vs rpm at every 10 Hz sample of the 30 s run.
- **Generator side** (you) reads that map and picks the **gear ratio** (and generator and load resistor) that maximise electrical energy into the load.

## The hand-off files

They're written to `results/<run.name>/` by every turbine run.

| file | contents |
|---|---|
| `turbine_map.csv` | long table `time_s, rpm, torque_Nm, power_W`: 301 time samples (0.0 … 30.0 s) × an rpm grid (`turbine.map.n_rpm`, 0 … max runaway rpm) |
| `turbine_torque_lines.csv` | the exact compact form: `time_s, stall_torque_Nm, runaway_rpm`. Torque at any speed is `stall_torque · (1 − rpm/runaway_rpm)`, clipped at 0 |
| `turbine_map_meta.json` | sample rate, duration, turbine design (rpm, diameters, efficiency, **rotor inertia** for spin-up) and turbine-only energy figures |

The torque falls linearly with speed at every instant, so `turbine_torque_lines.csv` loses nothing and is the easiest to use in an ODE. Peak turbine power at time t is at `runaway_rpm/2`.

Turbine-only reference energies in the meta file:
- `energy_best_constant_rpm_j`: the best possible with the shaft at one constant speed;
- `energy_max_power_tracking_j`: the upper bound, if the load could track peak power continuously.

Your electrical energy will be below these because of gearbox and generator losses.

Minimal reader:

```python
import numpy as np
lines = np.genfromtxt("results/baseline/turbine_torque_lines.csv", delimiter=",", names=True)
t, stall, runaway = lines["time_s"], lines["stall_torque_Nm"], lines["runaway_rpm"]
def turbine_torque(k, rpm):            # k = sample index (10 Hz)
    return max(stall[k] * (1 - rpm / runaway[k]), 0.0)
```

## Rules

- **Everything is on the 10 Hz grid** (t = 0, 0.1, …, 30.0 s). Outputs must use the same grid.
- **Your inputs go under `drivetrain:` in `config.yaml`.**

## Optional: running inside this pipeline

If you'd rather plug your model straight into the pipeline (to get both sides in one run), write `def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult` (see [`sizer/interfaces.py`](../interfaces.py)) and set `drivetrain.model: your.module:evaluate`. `run.py` then reports electrical energy next to the turbine figures. The turbine search does **not** use the drivetrain; the turbine is optimised on shaft energy alone.

Built-ins:
- `fixed_speed`: shaft held at design rpm, "electrical" = shaft power.
- `pmdc_placeholder`: spin-up ODE, gearbox, ideal brushed DC generator and resistor. Its motor constants are guesses.
