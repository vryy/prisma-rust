#!/usr/bin/env python3
"""Run the example necking with GTN on several meshes and plot force against elongation, for the
local model and for the nonlocal one by gradient theory.

Usage, from any folder:

    python3 scripts/plot/necking.py                        # 5, 8, 10, 16 and 20 cells, about an hour
    python3 scripts/plot/necking.py --cells 5 8 10         # a few minutes
    python3 scripts/plot/necking.py --length 0.25 1        # one panel for each internal length, mm
    python3 scripts/plot/necking.py --cells 5 8 -- --steps 200 --total-lagrangian
                                                           # options after -- go to the example
    python3 scripts/plot/necking.py --no-run               # plot the results of the last run again
    python3 scripts/plot/necking.py --compare a b c        # plot folders of --out of the example

Writes necking.png to output/necking_plot or the folder of --out, next to the results of the
runs, local-<cells> and length-<mm>-<cells>. Needs matplotlib.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cells", type=int, nargs="+", default=[5, 8, 10, 16, 20],
                   help="cells along the radius, one run each")
    p.add_argument("--length", type=float, nargs="+", default=[0.5], help="internal lengths, mm")
    p.add_argument("--from", dest="start", type=float, metavar="MM",
                   help="elongation at which the plot starts; default 7, with --compare 0")
    p.add_argument("--out", type=Path, default=Path("output") / "necking_plot",
                   help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("--compare", type=Path, nargs="+", metavar="FOLDER",
                   help="run nothing, plot these results in one panel")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --steps 200")
    a = p.parse_args()
    if (a.no_run or a.compare) and a.example:
        p.error("--no-run and --compare take no options for the example")
    for name in ("--cells", "--length", "--out", "--gtn", "--mises", "--johnson-cook", "--inp"):
        if name in a.example:
            p.error(f"{name} cannot follow --")
    if min(a.cells) < 1 or min(a.length) <= 0:
        p.error("--cells and --length must be positive")
    a.cells, a.length = sorted(set(a.cells)), sorted(set(a.length))
    a.start = a.start if a.start is not None else 0.0 if a.compare else 7.0
    a.out = a.out.resolve()
    return a


def run(folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", "necking", "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def read(folder):
    """Elongation in mm and force in kN."""
    tables = sorted(folder.glob("necking*.csv"))
    if len(tables) != 1:
        sys.exit(f"{folder} has {len(tables)} files necking*.csv instead of one")
    with tables[0].open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [[float(r[c]) for r in rows] for c in ("elongation_mm", "force_kN")]


def plot(panels, start, path):
    """One panel for each title in `panels`, with a curve for each label."""
    try:
        import matplotlib
    except ImportError:
        sys.exit("this script needs matplotlib: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = (5.2 * max(len(panels), 1.3), 4.0)
    figure, axes = plt.subplots(
        1, len(panels), figsize=size, sharex=True, sharey=True, squeeze=False
    )
    for ax, (title, curves) in zip(axes[0], panels.items()):
        for i, (label, (u, force)) in enumerate(curves.items()):
            # light to dark with the number of cells
            shade = plt.cm.Blues(0.35 + 0.6 * i / max(len(curves) - 1, 1))
            ax.plot(u, force, color=shade, lw=1.8, label=label)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("elongation (mm)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    end = max(u[-1] for curves in panels.values() for u, _ in curves.values())
    axes[0][0].set_xlim(start, end)
    axes[0][0].set_ylim(bottom=0)
    axes[0][0].set_ylabel("force (kN)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(f"wrote {path}")


def main():
    a = arguments()
    if a.compare:
        panels = {"": {str(f): read(f) for f in a.compare}}
    else:
        kinds = {"local": ("local", [])}
        for l in a.length:
            title = f"gradient theory, internal length {l:g} mm"
            kinds[title] = (f"length-{l:g}", ["--length", f"{l:g}"])
        if not a.no_run:
            # coarse meshes first, they are fast
            for n in a.cells:
                for name, options in kinds.values():
                    cells = ["--cells", str(n)]
                    run(a.out / f"{name}-{n}", ["--gtn", *options, *cells, *a.example])
        panels = {
            title: {f"{n} cells": read(a.out / f"{name}-{n}") for n in a.cells}
            for title, (name, _) in kinds.items()
        }
    plot(panels, a.start, a.out / f"necking.{a.format}")


if __name__ == "__main__":
    main()
