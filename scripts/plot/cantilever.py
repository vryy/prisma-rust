#!/usr/bin/env python3
"""Run the example cantilever with --dynamics and plot the motion of its tip.

Usage, from any folder:

    python3 scripts/plot/cantilever.py                      # both methods
    python3 scripts/plot/cantilever.py --newmark            # or --explicit, only this one
    python3 scripts/plot/cantilever.py --format pdf
    python3 scripts/plot/cantilever.py --newmark -- --gamma 0.7 --t 0.5
                                                            # options after -- go to the example
    python3 scripts/plot/cantilever.py -- --load tip --updated-lagrangian
    python3 scripts/plot/cantilever.py --no-run             # plot the last run again

Without --shape after --, the example runs with --shape h20. --beta and --gamma go only to
--newmark, so that both methods can be plotted with them.

At t = 0 the beam is at rest in its undeformed shape. Its weight acts at once, a load at the tip
(--load tip) grows in proportion to time; --load-history step or ramp after -- changes that.

Writes cantilever.png with the deflection and the velocity of the tip over time to
output/cantilever_plot or the folder of --out, next to the results of the runs. The line is the
exact solution of Euler-Bernoulli beam theory for small vibrations, circles and squares the finite
elements; without beam theory a thin line joins these. The dashed line is the deflection if the load of this time were at rest.
Needs matplotlib.
"""

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# told apart also with colour vision deficiency, and by the marker
METHODS = {"explicit": ("#257de0", "o"), "newmark": ("#f47230", "s")}
NAMES = {"explicit": "explicit", "newmark": "Newmark"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = 40  # along each curve


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    method = p.add_mutually_exclusive_group()
    method.add_argument("--explicit", action="store_true", help="only this method")
    method.add_argument("--newmark", action="store_true", help="only this method")
    p.add_argument("--out", type=Path, help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --gamma 0.7")
    a = p.parse_args()
    if a.no_run and a.example:
        p.error("--no-run takes no options for the example")
    for name in ("--dynamics", "--explicit", "--newmark", "--out"):
        if name in a.example:
            p.error(f"{name} is set by this script and cannot follow --")
    a.methods = [m for m in METHODS if getattr(a, m)] or list(METHODS)
    a.out = (a.out or Path("output") / "cantilever_plot").resolve()
    if "--shape" not in a.example:
        a.example += ["--shape", "h20"]
    return a


def options(method, example):
    """Those of the example for this method: Newmark's parameters only for this one."""
    if method == "explicit":
        example = list(example)
        for name in ("--beta", "--gamma"):
            while name in example:
                i = example.index(name)
                del example[i:i + 2]
    return ["--dynamics", f"--{method}", *example]


def run(folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", "cantilever", "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def read(path):
    """Columns of a CSV file. An empty cell, where beam theory does not hold, is a gap."""
    if not path.exists():
        sys.exit(f"{path} is missing; run without --no-run")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no time steps")
    return {k: [float(r[k]) if r[k] else float("nan") for r in rows] for k in rows[0]}


def plot(plt, results, path):
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c8c8c8",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titlelocation": "left",
    })
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    # the solution of beam theory at the finest steps
    fine = max(results.values(), key=lambda r: len(r["time"]))
    end = fine["time"][-1]
    static = fine["static_deflection"]
    history = "acts at once" if static[0] == static[-1] else "grows with time"
    # millimetres for the stiff beam under its weight
    large = max(abs(v) for r in results.values() for v in r["deflection"])
    factor, unit = (1e3, "mm") if large < 0.1 else (1, "m")
    axes[0].plot(fine["time"], [factor * v for v in fine["static_deflection"]], "--", color=MUTED,
                 lw=1.2, label="static")
    for ax, name in zip(axes, ("deflection", "velocity")):
        theory = not all(math.isnan(v) for v in fine[f"beam_{name}"])
        if theory:
            ax.plot(fine["time"], [factor * v for v in fine[f"beam_{name}"]], color=INK, lw=1.5,
                    label="beam theory")
        for i, (method, r) in enumerate(results.items()):
            colour, marker = METHODS[method]
            if not theory:
                ax.plot(r["time"], [factor * v for v in r[name]], color=colour, lw=1.2)
            # At equal distances in time, as steps are not equal. Shifted, so that the markers of
            # one method do not hide those of the other.
            shift, last, picked = i / len(results), -1, []
            for j, t in enumerate(r["time"]):
                slot = int(t / end * MARKERS + shift)
                if slot != last:
                    picked.append(j)
                    last = slot
            ax.plot([r["time"][j] for j in picked], [factor * r[name][j] for j in picked],
                    marker, ms=5.5, mfc="white", mec=colour, mew=1.5,
                    label=f"{NAMES[method]}, {len(r['time'])} steps")
    axes[0].set(title="Deflection of the tip", ylabel=f"w, {unit}")
    axes[1].set(title="Velocity of the tip", ylabel=f"v, {unit}/s", xlabel="time, s")
    fig.suptitle(f"Cantilever from rest, under a load that {history}", x=0.065, ha="left",
                 fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.955), ncol=4,
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    print(f"output  : {path}")


def main():
    a = arguments()
    try:
        import matplotlib
    except ImportError:
        sys.exit("needs matplotlib: python3 -m pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not a.no_run:
        for method in a.methods:
            run(a.out / method, options(method, a.example))
    results = {m: read(a.out / m / "cantilever.csv") for m in a.methods}
    plot(plt, results, a.out / f"cantilever.{a.format}")


if __name__ == "__main__":
    main()
