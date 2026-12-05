"""The generator + load half on its own: torque vs speed and efficiency vs speed.

    python generator_curves.py 1hp 10          one generator, one load resistance
    python generator_curves.py 2hp 5 10 20     compare load resistances

Generators: 1hp, 2hp, pittman12, pittman24. Writes curves/<name>.png and one
CSV per resistance. From Python:  generator_curves(BALDOR_1HP, 10.0)
"""
import csv
import os
import sys

from gensizer.generator import BY_KEY
from gensizer.plots import SERIES, plot_generator_curves

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "curves")


def generator_curves(gen, R, n=300):
    """Torque vs speed and efficiency vs speed for generator `gen` into R ohm.

    Returns a dict of arrays over speed, from standstill to the first rating
    reached: rpm, torque [N m], efficiency [0-1], V, I, p_load, p_shaft [W], plus
    'limit' ('voltage' or 'current') and 'efficiency_ceiling'."""
    return gen.curves(R, n=n)


def write_csv(c, path):
    cols = [("rpm", "rpm", 1), ("torque", "torque_Nm", 1), ("efficiency", "efficiency_pct", 100),
            ("V", "load_V", 1), ("I", "current_A", 1), ("p_load", "load_W", 1),
            ("p_shaft", "shaft_W", 1), ("p_copper", "copper_W", 1), ("p_brush", "brush_W", 1),
            ("p_noload", "friction_W", 1)]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([name for _, name, _ in cols])
        for i in range(len(c["rpm"])):
            w.writerow([f"{c[key][i] * k:.4g}" for key, _, k in cols])


def main(argv):
    if len(argv) < 2 or argv[0] not in BY_KEY:
        sys.exit(__doc__)
    gen = BY_KEY[argv[0]]
    resistances = [float(x) for x in argv[1:]]
    if len(resistances) > len(SERIES):
        sys.exit(f"at most {len(SERIES)} resistances per plot")
    os.makedirs(OUT, exist_ok=True)
    stem = os.path.join(OUT, f"{argv[0]}_{'-'.join(f'{r:g}' for r in resistances)}ohm")
    plot_generator_curves(gen, resistances, stem + ".png")
    print(f"{gen.name}")
    for r in resistances:
        c = generator_curves(gen, r)
        write_csv(c, os.path.join(OUT, f"{argv[0]}_{r:g}ohm.csv"))
        print(f"  {r:5g} ohm: up to {c['rpm'][-1]:.0f} rpm ({c['limit']} rating), "
              f"{c['torque'][-1]:.2f} N m, {c['V'][-1]:.0f} V, {c['I'][-1]:.1f} A, "
              f"{c['p_load'][-1]:.0f} W load, efficiency {100 * c['efficiency'][-1]:.1f} %")
    print(f"wrote {stem}.png and CSV")


if __name__ == "__main__":
    main(sys.argv[1:])
