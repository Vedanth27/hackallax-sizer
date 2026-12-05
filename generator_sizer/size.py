"""Run the sizer on an input file.

    python size.py inputs/baseline.yaml              evaluate the design in the file
    python size.py inputs/optimize.yaml              sweep within bounds, then evaluate the best
    python size.py inputs/baseline.yaml --no-plots   numbers only

Results go to runs/<name>/: summary.json, 10 Hz timeseries.csv, curve CSVs and plots.
"""
import sys

from gensizer.sizer import report, size


def main(argv):
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the report has units like g·m²
    summary = size(paths[0], plots="--no-plots" not in argv)
    print(report(summary))
    print(f"\nresults in {summary['out_dir']}")


if __name__ == "__main__":
    main(sys.argv[1:])
