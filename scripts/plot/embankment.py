#!/usr/bin/env python3
"""Run the example embankment and plot settlement and excess pore pressure over time.

Usage, from any folder:

    python3 scripts/plot/embankment.py
    python3 scripts/plot/embankment.py --format pdf
    python3 scripts/plot/embankment.py -- --cells 10 --wait 60   # options after -- go to the example
    python3 scripts/plot/embankment.py --no-run                  # plot the last run again

Writes embankment.png to output/embankment or the folder of --out, next to the results of the
run. Shaded: the time in which a lift is built. Needs matplotlib.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# told apart also with colour vision deficiency, and by the line
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --cells 10")
    a = p.parse_args()
    if a.no_run and a.example:
        p.error("--no-run takes no options for the example")
    if "--out" in a.example:
        p.error("--out is set by this script and cannot follow --")
    a.out = (a.out or Path("output") / "embankment").resolve()
    return a


def run(folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", "embankment", "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def read(path):
    if not path.exists():
        sys.exit(f"{path} is missing; run without --no-run")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no time steps")
    # the state before construction, which the table leaves out
    return {k: [0.0] + [float(r[k]) for r in rows] for k in rows[0]}


def plot(plt, r, path):
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c8c8c8",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titlelocation": "left",
    })
    t = r["days"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, height_ratios=[1, 2, 2])
    axes[0].plot(t, r["fill_m"], color=INK)
    axes[0].set(title="Height of the embankment", ylabel="m", ylim=(0, None))
    axes[1].plot(t, r["settlement_mm"], color=BLUE, label="settlement in the middle")
    axes[1].plot(t, r["toe_outward_mm"], "--", color=ORANGE, label="toe, outwards")
    axes[1].set(title="Displacement of the ground surface", ylabel="mm", ylim=(0, None))
    axes[1].invert_yaxis()
    axes[2].plot(t, r["p_max_kpa"], "--", color=ORANGE, label="largest anywhere")
    axes[2].plot(t, r["p_middle_kpa"], color=BLUE, label="in the middle, between peat and clay")
    axes[2].set(title="Excess pressure of the water", ylabel="kPa", ylim=(0, None),
                xlabel="days since the start of construction")
    for ax in axes[1:]:
        ax.legend(frameon=False)
    # stages 1 and 3 build a lift
    for stage in (1, 3):
        inside = [i for i, s in enumerate(r["stage"]) if s == stage]
        for ax in axes:
            ax.axvspan(t[inside[0] - 1], t[inside[-1]], color="#000000", alpha=0.07, lw=0)
    axes[2].set_xlim(0, t[-1])
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    a = arguments()
    try:
        import matplotlib
    except ImportError:
        sys.exit("needs matplotlib: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not a.no_run:
        run(a.out, a.example)
    path = a.out / f"embankment.{a.format}"
    plot(plt, read(a.out / "embankment.csv"), path)
    print(path)


if __name__ == "__main__":
    main()
