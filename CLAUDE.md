# Project rules

- **One input file.** Every problem input lives in `config.yaml` (units in key names). Don't hardcode inputs in code.
- **Stages are separate.** fluids → turbine → drivetrain talk only through the dataclasses in `sizer/interfaces.py`. The drivetrain (gearbox + generator) is owned by a teammate: don't change their model; keep the `evaluate(shaft, cfg) -> DrivetrainResult` contract stable.
- **Turbine side and generator side are designed separately.** The turbine side ends at the turbine map (torque/power vs rpm at 10 Hz, exported to results/<name>/turbine_map*.csv/json). The generator side picks the gear ratio from that map. The turbine search objective is shaft energy (`turbine.objective`), never a drivetrain model.
- **Regulator fixed at 125 psig** (competition rule) - not a design variable.
- **Search ranges live in `search.yaml`** (not config.yaml).
- **Real-gas air** (CoolProp via thermoprop.Fluid) is the default; don't fall back to a perfect gas or thermoprop IdealGas('air'), which is invalid below 200 K.
- **10 Hz everywhere.** Every time series passed between components is on `time_grid(duration, run.sample_rate_hz)` (10 Hz, t = 0 .. duration inclusive). `pipeline.run_case` checks this with `check_grid`.
- Fluids modelling uses FullFlow; turbine sizing uses RocketTurbines.
- Git: commit and push directly to `main`. No branches or PRs.
- Python 3.11 venv in `.venv`. PYroMat must stay `<3`.
