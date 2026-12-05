# Project rules

- **One input file.** Every problem input lives in `config.yaml` (units in key names). Don't hardcode inputs in code.
- **Stages are separate.** fluids → turbine → drivetrain talk only through the dataclasses in `sizer/interfaces.py`. The drivetrain (gearbox + generator) is owned by a teammate: don't change their model; keep the `evaluate(shaft, cfg) -> DrivetrainResult` contract stable.
- **10 Hz everywhere.** Every time series passed between components is on `time_grid(duration, run.sample_rate_hz)` (10 Hz, t = 0 .. duration inclusive). `pipeline.run_case` checks this with `check_grid`.
- Fluids modelling uses FullFlow; turbine sizing uses RocketTurbines.
- Git: commit and push directly to `main`. No branches or PRs.
- Python 3.11 venv in `.venv`. PYroMat must stay `<3`.
