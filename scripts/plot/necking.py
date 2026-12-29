#!/usr/bin/env python3
"""Force against elongation for several runs of the example `necking`, for example with
different meshes.

    python3 scripts/plot/necking.py <folder or csv> ... [--out mesh.png] [--from <mm>]

One panel for each kind of run (the name of the CSV and the folder up to its last number), one
line for each run. Needs matplotlib.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tables(paths):
    for p in map(Path, paths):
        yield from sorted(p.glob("necking*.csv")) if p.is_dir() else [p]


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [[float(r[c]) for r in rows] for c in ("elongation_mm", "force_kN")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="folders of --out, or CSV files")
    parser.add_argument("--out", default="necking.png")
    parser.add_argument("--from", dest="start", type=float, default=0.0, metavar="mm")
    args = parser.parse_args()

    panels = {}
    for path in tables(args.runs):
        name = path.parent.name
        number = re.search(r"(\d+)$", name)
        kind = name[: number.start()].rstrip("-_") if number else name
        panels.setdefault(kind, []).append((int(number[1]) if number else 0, name, path))
    if not panels:
        parser.error("no necking*.csv found")

    size = (5.2 * len(panels), 4.0)
    figure, axes = plt.subplots(
        1, len(panels), figsize=size, sharey=True, sharex=True, squeeze=False
    )
    end = 0.0
    for ax, (kind, runs) in zip(axes[0], panels.items()):
        runs.sort()
        for i, (_, name, path) in enumerate(runs):
            # light to dark with the number
            shade = plt.cm.Blues(0.35 + 0.6 * i / max(len(runs) - 1, 1))
            u, force = read(path)
            end = max(end, u[-1])
            ax.plot(u, force, color=shade, lw=1.8, label=name)
        ax.set_title(kind, loc="left")
        ax.set_xlabel("elongation (mm)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    axes[0][0].set_xlim(args.start, end)
    axes[0][0].set_ylabel("force (kN)")
    figure.tight_layout()
    figure.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
