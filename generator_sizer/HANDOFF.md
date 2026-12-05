# Handoff: Hackallax generator sizer (electrical side)

You are picking up the electrical / generator-sizing work for Tymur's team at the Hackallax hardware hackathon (Parallax Factory, Brisbane CA). Tymur owns everything electrical and electronics. A teammate (turbomachinery lead) is building a separate **turbine sizer**. Your job: build the **dynamic generator sizer + optimizer** in this folder and keep the judge-facing electrical justification current.

## Deadlines (Pacific time)
- Submissions due **Sun Dec 6, 2:00 PM**. Live 30 s air motor test **3:00 PM**. ~3 min presentation + 1-2 min judge Q&A.
- Repo must be **public** (event rule). Ask Tymur before committing, pushing, or overwriting files.

## Team goal
Win **Total Energy** (30 s energy into the load) and **Best Engineering** (judged on elegance, best use of manufacturing methods, originality, simplicity, robustness). Peak power is secondary. Every chosen value must have a clear, diagram-backed justification.

## Challenge rules (from the official spec)
- Engine runs 30 s on compressed air, compressor off, blowing down a 15 gal Dewalt tank.
- **Updated rule (Dec 5):** blowdown starts at **120 psig** through a **25 ft flex hose** (1/4 in industrial QDs; engine has 1/4 NPT male QD fitting). Exact hose ID / data pending from Tymur; assume 1/4 in ID until then.
- Score: P = V^2/R across the load resistor, measured by the **judges' oscilloscope/logger** (we build no logger). Winding losses are not scored.
- Load bank: 6 x 1 ohm, 4 x 10 ohm, 2 x 33 ohm, 1 kW each, series/parallel only. Optimizer must choose realizable values.
- Gearbox allowed. Coupling: female 6-slot spline socket (major 32.5, minor 28.5, slot 7.5 mm, 0.5 mm radius, 32 mm deep). Small-motor mount: 150 mm face, 4 x M5 on 130 mm BC.
- **Structural limit (team):** max **12 N·m** at the generator input, including start-up transient.

## Generator options
| Motor | Kv V/rpm | Kt N·m/A | Rw ohm | No-load N·m | I cont | V rating |
|---|---|---|---|---|---|---|
| Baldor CDP3450 1 hp | 0.0333 | 0.318 | 0.425 | 0.22 | 9.7 A | 90 V |
| Baldor CDP3590 2 hp | 0.0715 | 0.682 | 0.494 | 0.48 | 10 A | 180 V |
| Pittman 14203S010 12 V | 0.00342 | 0.0327 | 0.37 | 0.011 | 4.5 A | |
| Pittman 14203S009 24 V | 0.00685 | 0.0654 | 1.38 | 0.011 | 2.8 A | |

## Where the analysis stands
- Original (225 psi) study: 2 hp Baldor, fixed 12 ohm (4x10 as 2s2p + 2x1 series), ~1,600 rpm, ~14-16 kJ. Superseded by the rule change.
- **Under 120 psig / 25 ft hose (1/4 in assumed):** ~5.4 kJ over 30 s, ~280 W best 1 s. Optimum load ~10 ohm but 12 ohm within 0.2% (flat curve). Gear ratio rule: turbine free rpm / ~1,550 (2 hp). Running torque ~3.8 N·m, start-up up to ~9 N·m, so 12 N·m limit is met.
- **1 hp Baldor now edges the 2 hp by ~1%** in every case run, peaks ~76 V (under 90 V), needs half the gear reduction and half the shaft torque. Tymur has not yet decided whether to switch. Keep generator as a design variable.
- Fixed hard-wired load preferred: switched/tracking loads gain only 2.5-5% and add failure modes (open load at 100+ V = turbine overspeed). Fuse: 10 A fast-acting at the generator.
- Biggest remaining lever is mechanical: nozzle throat ~8-9 mm^2 total with 1/4 in hose (~12 mm^2 with 3/8 in).
- Two earlier models disagree ~10% on hose modelling (14.3 vs 15.9 kJ at old rules). Reconcile into one supply model.

## Architecture (agreed draft, awaiting Tymur's OK): see ARCHITECTURE.md in this folder
Python package `gensizer/`:
- `supply`: tank + hose + QD flow; states tank mass and temperature; hose solved quasi-statically each step.
- `turbine`: interface only, with adapters for a CSV map or the teammate's code. Contract (turbine shaft, SI): torque(p_in, T_in, omega), effective flow area or mdot(p_in, omega), inertia J, max rpm. CSV grid of ~3 pressures x 10 speeds is acceptable.
- `drivetrain` (gear ratio, efficiency, inertia; optional two-mass coupling to get true spline torque peak), `generator` (catalog above), `loadbank` (enumerates all realizable resistances and their wiring).
- `sim`: time-domain integration over the 30 s blowdown (states: tank mass, tank temperature, shaft speed). Spin-up matters: a few g·m^2 turbine geared ~10:1 is ~0.3 kg·m^2 at the generator.
- `optimize`: choose generator x realizable R_L, search gear ratio; hard limits 12 N·m (incl. start-up), voltage, current, rpm, resistor power; ~4,000 runs; robustness pass at ±20% turbine torque and hose loss on top 5. Must be callable from the turbine sizer's loop.
- `report`: figures for the judges.

## Existing material
- **This folder already holds the current (quasi-steady) model:** air.py, model.py (2 hp Baldor, 12 ohm), make_figures.py, build_page.py, figs/, results.json, overview.html, turbine_curve_template.csv, README.md. Use model.py's ~5.4 kJ / ~280 W as the quasi-steady regression target (J -> 0). Keep these files until the new package matches them, then move into `gensizer/` or `scripts/` with Tymur's OK.
- **This folder is not a git repo yet.** Ask Tymur before `git init`, committing or pushing.
- Copies in project files: `electrical/generator-and-load.md` (analysis), `electrical/diagrams/` (air.py with HOSE_ID, HOSE_LEN, QD_AREA, P0_TANK_PSIG; make_figures.py; build_page.py; turbine_curve.csv; README).
- Judge brief page: https://claude.ai/artifact/SDGZx5VE7g5dNkqE8BHmuv (wiring schematic + six plots; regenerate when real turbine data arrives).

## Open items
1. Tymur's OK on ARCHITECTURE.md, then build it. Questions still open with him: is the turbine sizer in Python; OK to move current scripts into the package once matched; OK to `git init`.
2. Decide 1 hp vs 2 hp Baldor.
3. Exact hose data (ID, length, QD flow area) from Tymur; update supply model.
4. Turbine map, inertia and max rpm from the turbomachinery lead; confirm start-up torque under 12 N·m.
5. Regenerate judge figures from the reconciled model.

## Working style
Tymur likes first-principles explanations, concise answers, and numbers with their reasoning. Mark any value that depends on assumed turbine performance.
