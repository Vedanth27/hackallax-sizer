# Drivetrain section (gearbox + generator + load)

This folder belongs to whoever owns the gearbox and generator. The fluids and turbine stages never import anything from here except through `evaluate()`.

## What you receive

A `TurbineShaftModel` from [`sizer/interfaces.py`](../interfaces.py):

| field | meaning |
|---|---|
| `torque(t, rpm)` | turbine shaft torque [N·m] at time `t` [s] and turbine speed `rpm`. It falls linearly with speed: stall torque at 0 rpm, zero at runaway. |
| `power(t, rpm)` | the same thing as power [W] |
| `rotor_inertia` | turbine rotor inertia [kg·m²] |
| `duration` | scored run length [s] (30) |
| `design` | `TurbineDesign`: design rpm, shaft power, efficiency and geometry |

The air supply decays during the run, so torque depends on `t`. Your load sets the speed, so you decide the rpm trajectory.

## What you return

A `DrivetrainResult`: time, turbine rpm, shaft power, **electrical power into the load (the score)**, energy, 30 s average and best 1 s peak (`interfaces.rolling_peak` computes the peak for you). Put anything else (current, voltage, gearbox losses) in `extra`.

## Plugging in

1. Write `def evaluate(shaft: TurbineShaftModel, cfg: dict) -> DrivetrainResult` anywhere, for example `sizer/drivetrain/my_model.py`.
2. Put your inputs under `drivetrain:` in `config.yaml`. That section is passed to you as is (`cfg["drivetrain"]`), so add whatever keys you need.
3. Set `drivetrain.model: sizer.drivetrain.my_model:evaluate`, or register a short name in `BUILTIN` in `__init__.py`.
4. Run `python run.py`, or `python run.py --sweep` with your keys in `sweep:` (for example `drivetrain.gear_ratio`, `drivetrain.load_resistance_ohm`).

To test without running the fluids and turbine stages, build a fake shaft model:

```python
import numpy as np
from sizer.interfaces import TurbineShaftModel
shaft = TurbineShaftModel(design=None, time=np.linspace(0, 30, 121),
                          torque=lambda t, rpm: 1.5 * (1 - t / 60) * (1 - rpm / 60000),
                          rotor_inertia=2e-4, duration=30.0)
```

## Built-ins

- `fixed_speed`: the turbine is held at design rpm and the score is shaft energy. Used to optimise the turbine side on its own.
- `pmdc_placeholder`: spin-up ODE, a constant-efficiency gearbox, an ideal brushed DC generator and a resistor. **The motor constants in config.yaml are guesses**; replace them with datasheet values.
