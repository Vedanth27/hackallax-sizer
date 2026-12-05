# Electrical design figures (regenerable)

Current rules (Dec 5): blowdown from 120 psig through 25 ft flex hose.

- `air.py` – tank (120 psig start) → 25 ft hose → QD → turbine nozzle. Hose ID, friction, QD area ASSUMED: edit when organisers share data.
- `model.py` – air state → turbine → gearbox → Baldor CDP3590 → 12 Ω load model. ASSUMED values marked.
- `make_figures.py` – writes `figs/*.svg|png` (deck-ready PNGs at 200 dpi) and `results.json`.
- `build_page.py` – rebuilds `overview.html` (the judges' design brief) from those.
- `figs/01_schematic.svg/png` – wiring schematic (hand-drawn SVG; edit text directly).

When real turbine data exists: copy `turbine_curve_template.csv` to `turbine_curve.csv`,
fill in measured inlet_psig / turbine_rpm / torque_Nm, set GEAR_RATIO in model.py, then

    pip install matplotlib numpy cairosvg
    python3 make_figures.py && python3 build_page.py

The generator is a dynamometer: from a load-voltage trace V (bench meter or judges' trace) with load RL,
I = V/RL, rpm = (V + I*0.494 + 2)/0.0715, torque = 0.682*I + 0.48 N·m (×gear for turbine side).

Structural limit: 12 N·m at generator input (T_MAX_GEN). Steady running is ~3.8 N·m (120 psig, 1/4" hose); start-up torque depends on turbine inertia referred to the generator (figs/07_startup_torque).
