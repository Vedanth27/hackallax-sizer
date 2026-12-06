# CAD reference: turbine rotor and nozzle

How to turn the sizer's outputs into CAD. Every design run (`python run.py`, or the best design from `python run.py --search`) writes these files to `results/<run.name>/`:

| File | What it holds |
|---|---|
| `cad_geometry.json` | every dimension below (mm, deg) |
| `rotor_blade_profile.csv` | closed rotor blade section outline, `x_axial_mm, y_circumferential_mm` |
| `rotor_camber_line.csv` | rotor blade camber (centre) line, same axes |
| `nozzle_profile.csv` | nozzle passage walls (inlet, throat, exit points of each wall), same axes |
| `blades.png` | picture of all of it, to check against |
| `performance.txt` | full performance report, including a `geometry_mm` section with the same numbers |

Always take numbers from the files for the design you are building. The values quoted below are examples only (some from an older default design).

Note (Dec 2026): earlier exports used RocketTurbines' stage-average exit angle (which folds partial-admission/disk-friction losses into the triangle) as the blade exit angle - e.g. +49.9°. That was wrong; the exit metal angle is now the blade-row exit flow angle, close to −β1. Re-export any blade made from an older file.

## Coordinate system and conventions

- **Units:** mm and degrees.
- **Axial (x):** along the shaft, in the flow direction: nozzle → rotor.
- **Circumferential (y):** along the rotor circumference at the mean diameter, positive in the direction the blades move (the rotation direction). The cascade view in `blades.png` is the rotor "unrolled" flat at the mean diameter.
- **Radial:** from the shaft axis outwards.
- **Angles are measured from the axial direction:** 0° means flow straight along the shaft; 90° means flow purely circumferential (tangential). Positive angles point toward +y (the direction of blade motion).
- **Profile CSVs are drawn at the mean diameter.** Their y values are arc lengths along that circle (y = radius × angle).

## Rotor

| Key in `cad_geometry.json → rotor` | Meaning | Example |
|---|---|---|
| `D_tip` | blade tip diameter | 119.16 |
| `D_hub` | hub diameter (blade root) | 109.23 |
| `D_mean` | mean diameter, (D_tip + D_hub)/2; the profile CSVs are drawn here | 114.19 |
| `blade_height` | radial blade length, (D_tip − D_hub)/2 | 4.97 |
| `blade_count` | number of blades, evenly spaced | 66 |
| `pitch_at_D_mean` | blade spacing along the mean circle, π·D_mean / blade_count | 5.44 |
| `chord` | straight-line distance from leading edge (LE) to trailing edge (TE) | 15.56 |
| `axial_width` | axial extent of the blade, LE to TE (= chord for the impulse blade, rotor_width_to_chord = 1) | 15.56 |
| `stagger_y_offset_TE` | circumferential offset of the TE from the LE (≈ 0 for the impulse blade) | 0 |
| `inlet_metal_angle_beta1_from_axial` | blade camber angle at the LE | 79.3° |
| `exit_metal_angle_beta2_from_axial` | blade camber angle at the TE (negative: leans against rotation; impulse blade ≈ −β1) | −73.2° |
| `turning_beta1_minus_beta2` | flow turning done by the blade | 152.4° |
| `LE_thickness`, `TE_thickness` | edge thickness (flat ends, ≥ 0.8 mm SLS floor) | 0.8 |
| `max_thickness` | thickness at mid-chord | 1.6 |
| `passage_opening_inlet` / `_exit` | free gap between neighbouring blades at the LE / TE, normal to the flow: pitch·cos β − t | see file |
| `passage_narrowest` | narrowest free gap anywhere between neighbouring blades (measured on the blade outline); must stay ≥ 0.6 mm | see file |
| `tip_clearance_radial` | gap between blade tip and casing; casing bore = D_tip + 2 × this (≥ 0.6 mm required) | 0.6 |
| `shroud` | ring joining the blade tips, sealed to the casing with a labyrinth (see the Shroud section) | enabled |
| `partial_admission_rotor` | `enclosed`: the casing closely surrounds the rotor outside the nozzle arc (cuts windage). `free`: rotor spins in open space there | enclosed |
| `design_rpm` | design speed | 19,007 |

**Blade overlap:** `blade_height` is the BUILT blade height. It is deliberately taller than the nozzle slot (`throat_height_radial`) so the jet, which swells as it leaves the converging nozzle and spreads over the 0.6 mm axial gap, lands fully on the blades. Centre both the nozzle and the blade band radially on `D_mean`.

### Shroud (`cad_geometry.json → rotor → shroud`)
The blade tips are joined by a continuous ring (shroud), printed with the rotor. The casing seals against the ring's outer surface with a half-labyrinth: teeth on the casing (or on the ring) pointing at the other part.

| Key | Meaning | Example |
|---|---|---|
| `ring_thickness_radial` | radial thickness of the ring, sitting on top of the blades from D_tip outward | 0.8 |
| `ring_outer_diameter` | ring OD = D_tip + 2 × thickness | 120.8 |
| `ring_axial_width` | ring axial width = rotor blade axial width | 9.57 |
| `seal_teeth` | number of labyrinth teeth | 3 |
| `seal_teeth_spacing_axial` | axial spacing between teeth | 4.78 |
| `seal_radial_clearance` | radial gap from tooth tip to the opposite surface (≥ 0.6 mm required) | 0.6 |
| `casing_bore_over_teeth` | bore at the tooth tips = ring OD + 2 × seal clearance | 122.0 |

Axial gaps between the ring and the casing: keep ≥ 0.6 mm (print floor). The model uses a much smaller value internally; it has little effect on the predicted performance.

### Building the rotor
1. Make a disc of diameter `D_hub`; its axial thickness is at least `axial_width`. Shaft, bore and hub design are up to you.
2. Sketch the blade section from `rotor_blade_profile.csv` (a closed spline through the points). x is axial, y circumferential, LE at (0, 0).
3. Wrap or project that section onto the cylinder at `D_mean`, then extend it radially from `D_hub` to `D_tip`, where it meets the shroud ring. The blade has the same section at every radius: no twist, no taper. The model is meanline, and the blade is only ~5 mm tall.
   - Simpler acceptable approximation: extrude the flat section radially from the hub to the tip. At ~4% height-to-diameter the error is negligible.
4. Circular-pattern the blade `blade_count` times around the shaft axis.
5. Orientation check: with the shaft axis pointing downstream (nozzle → rotor), the blade LE faces the nozzle, and the blade's curvature should match `blades.png`. The rotor turns toward +y.

The blade shape is a smooth cubic camber line that matches the inlet angle, exit angle, chord and axial width exactly, with a thickness distribution from 0.8 mm (edges) to 1.6 mm (mid-chord). RocketTurbines gives those four numbers but no shape, so the shape between them is ours. Any smooth blade with the same angles, chord, width and edge thicknesses is equally valid.

## Nozzle (stator)

| Key in `cad_geometry.json → nozzles` | Meaning | Example |
|---|---|---|
| `type` | `converging`: plain nozzle, exit = throat (choked). `cd`: converging-diverging | converging |
| `shape` | `slot`: rectangular passage. `round`: drilled hole | slot |
| `count` | number of nozzles | 1 |
| `angle_alpha1_from_axial` | nozzle centreline angle, measured from the shaft axis toward the direction of rotation | 79.92° |
| `throat_width` | slot width at the throat, in the blade-to-blade plane (narrow dimension) | 1.45 |
| `throat_height_radial` | slot height at the throat, radial; equal to the rotor blade height | 4.97 |
| `exit_width`, `exit_height_radial` | slot size at the exit (= throat for a converging nozzle) | 1.45 × 4.97 |
| `area_ratio_exit_over_throat` | exit/throat area (1.0 for converging) | 1.0 |
| `converging_length_along_axis` | length of the converging section along the nozzle centreline | 1.74 |
| `diverging_length_along_axis` | length of the diverging section (0 for converging) | 0 |
| `total_throat_area_mm2` | throat area of all nozzles together (set by the air supply) | 7.21 |
| `radius_of_nozzle_centreline` | radius of the nozzle exit centre = D_mean / 2 | 57.10 |
| `admission_arc` | arc of the circumference fed by nozzles | 17.64° |
| `nozzle_centre_angles_in_arc` | angular positions of the nozzle centres, measured from the middle of the arc | [0.0] |
| `axial_gap_nozzle_exit_to_rotor_LE` | axial distance from the nozzle exit plane to the rotor blade LE | 2.39 |

### Building the nozzle block
1. The nozzle exit plane is a flat face perpendicular to the shaft, `axial_gap_nozzle_exit_to_rotor_LE` upstream of the rotor blade LE.
2. Each nozzle is a rectangular slot: `throat_width` wide (circumferential direction, measured normal to the nozzle centreline) by `throat_height_radial` tall (radial), centred radially at `radius_of_nozzle_centreline`. That's the same radial band as the rotor blades.
3. The slot centreline is inclined `angle_alpha1_from_axial` from the shaft axis, leaning in the direction of rotation. At ~80° the jet is nearly tangential, so the slot is long and shallow and its opening on the exit face is stretched. The opening's circumferential length is `exit_width / cos(alpha1)`, about 8.3 mm here.
4. Upstream of the throat, the passage converges over `converging_length_along_axis` from about twice the throat width. Its exact inlet shape is not critical; keep it smooth. `nozzle_profile.csv` gives the wall points (inlet, throat, exit) for both walls in the blade-to-blade plane, with the exit centre at (0, 0).
5. Feed the slot(s) from a plenum connected to the supply hose.
6. With several nozzles, place them evenly inside `admission_arc` at the angles in `nozzle_centre_angles_in_arc`.

## Checks before you print
- All walls ≥ 0.8 mm; all gaps and clearances ≥ 0.6 mm (Formlabs SLS Nylon 12). The sizer already checks the narrowest rotor passage, blade edges, nozzle throat and tip clearance. Also check anything you add yourself: casing walls, plenum, and so on.
- Seal/tip clearance is 0.6 mm (the minimum allowed). With the shroud, the model predicts almost no leakage loss in this impulse stage (no pressure difference across the rotor), so more clearance is cheap if you need it. Ask for a re-run to confirm.
- Rotor stress: the shroud ring is held by a blade every few mm, so its stress is small (ring bending between blades + blade tension, a few MPa); the sizer does not limit it. The critical part is the HUB DISC around the shaft bore: hoop stress there is roughly 0.8·ρ·u_rim² (≈ 35–40 MPa for an 8 in rotor at 20k rpm vs ~48 MPa for SLS Nylon 12). Keep the bore small, thicken the disc toward the centre, or use a metal hub/insert. Keep seal teeth on the casing, not on the ring.
- Never scale the parts. All dimensions come from one consistent design point; if anything must change, change it in config.yaml and re-run.
