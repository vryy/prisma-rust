#!/usr/bin/env python3
"""Run the example masonry_wall and plot the force against the displacement, and the cracks at the end.

Usage, from any folder:

    python3 scripts/plot/masonry_wall.py                         # pressure 0.30 N/mm2
    python3 scripts/plot/masonry_wall.py --pressure 0.3 1.21     # one curve and one wall for each
    python3 scripts/plot/masonry_wall.py -- --cells 4 --cpu      # options after -- go to the example
    python3 scripts/plot/masonry_wall.py --no-run                # plot the results of the last run again

Writes masonry_wall.png to output/masonry_wall_plot or the folder of --out, next to the results of the
runs, pressure-<N/mm2>. Needs numpy and matplotlib.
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
    p.add_argument("--pressure", type=float, nargs="+", default=[0.3], help="N/mm2, one run each")
    p.add_argument("--scale", type=float, default=40, help="of the displacements in the picture")
    p.add_argument("--out", type=Path, default=Path("output") / "masonry_wall_plot",
                   help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --cells 4")
    a = p.parse_args()
    if a.no_run and a.example:
        p.error("--no-run takes no options for the example")
    for name in ("--pressure", "--out"):
        if name in a.example:
            p.error(f"{name} cannot follow --")
    if min(a.pressure) <= 0:
        p.error("--pressure must be positive")
    a.out = a.out.resolve()
    return a


def run(folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", "masonry_wall", "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def read_curve(folder):
    """Displacement in mm and force in kN."""
    table = folder / "masonry_wall.csv"
    if not table.exists():
        sys.exit(f"{table} is missing")
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [[float(r[c]) for r in rows] for c in ("displacement_mm", "force_kN")]


def read_vtk(path):
    """Points, cells and fields of a file of the example."""
    import numpy as np

    lines = path.read_text().splitlines()
    fields, i = {}, 0

    def table(count):
        return np.array([l.split() for l in lines[i + 1 : i + 1 + count]], dtype=float)

    while i < len(lines):
        word = lines[i].split()
        count = 0
        if word[:1] == ["POINTS"]:
            count = int(word[1])
            points = table(count)[:, :2]
        elif word[:1] == ["CELLS"]:
            count = int(word[1])
            cells = [[int(n) for n in l.split()[1:]] for l in lines[i + 1 : i + 1 + count]]
        elif word[:1] == ["VECTORS"]:
            count = len(points)
            fields[word[1]] = table(count)
        elif word[:1] == ["FIELD"]:
            i += 1
            name, _, count = lines[i].split()[:3]
            count = int(count)
            fields[name] = table(count)
        i += 1 + count
    return points, cells, fields


def draw_wall(ax, folder, scale):
    """The deformed wall, with the interfaces as lines that become thicker and darker with damage."""
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.pyplot import cm

    files = sorted(folder.glob("step_*.vtk"))
    if not files:
        sys.exit(f"{folder} has no files step_*.vtk")
    points, cells, fields = read_vtk(files[-1])
    x = points + scale * fields["displacement"][:, :2]
    joint = fields["masonry_joint"][:, 0] > 0
    young = fields["youngs_modulus"][:, 0]
    corners = [c[:3] if len(c) == 3 else c[:4] for c in cells]
    solids = [x[c] for c, j in zip(corners, joint) if not j]
    brick = young[~joint] > young[~joint].min()
    colors = ["#cf9a80" if b else "#dddddd" for b in brick]
    ax.add_collection(PolyCollection(solids, facecolors=colors, edgecolors="none"))
    damage = fields["interface_damage"][joint, 0]
    lines = [x[c[:2]] for c, j in zip(cells, joint) if j]
    ax.add_collection(LineCollection(
        lines, colors=cm.inferno_r(0.1 + 0.9 * damage), linewidths=3 * damage))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    a = arguments()
    folders = {p: a.out / f"pressure-{p:g}" for p in a.pressure}
    if not a.no_run:
        for p, folder in folders.items():
            run(folder, ["--pressure", f"{p:g}", *a.example])
    try:
        import matplotlib
    except ImportError:
        sys.exit("this script needs matplotlib: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(folders)
    figure, axes = plt.subplots(1, 1 + count, figsize=(5 + 4.4 * count, 4.4))
    for i, (p, folder) in enumerate(folders.items()):
        shade = plt.cm.Blues(0.9 - 0.5 * i / max(count - 1, 1))
        axes[0].plot(*read_curve(folder), color=shade, lw=1.8, label=f"{p:g} N/mm²")
        draw_wall(axes[1 + i], folder, a.scale)
        axes[1 + i].set_title(f"{p:g} N/mm², displacements x {a.scale:g}", fontsize=11)
    axes[0].set_xlabel("displacement of the upper beam (mm)")
    axes[0].set_ylabel("horizontal force (kN)")
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(bottom=0)
    axes[0].grid(alpha=0.25)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, title="pressure")
    figure.tight_layout()
    path = a.out / f"masonry_wall.{a.format}"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
