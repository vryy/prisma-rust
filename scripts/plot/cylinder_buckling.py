#!/usr/bin/env python3
"""Run the example cylinder_buckling with several imperfections and plot force and shape.

Usage, from any folder:

    python3 scripts/plot/cylinder_buckling.py
    python3 scripts/plot/cylinder_buckling.py --imperfection 0.05 0.1    # parts of the thickness
    python3 scripts/plot/cylinder_buckling.py --format pdf
    python3 scripts/plot/cylinder_buckling.py -- --elastic --length 100
                                                            # options after -- go to the example
    python3 scripts/plot/cylinder_buckling.py --no-run      # plot the last run again

Without --press after --, the plate moves by 5.5 mm, not as far as in the example by default, to
save time.

Writes cylinder_buckling.png to output/cylinder_buckling_plot or the folder of --out, next to
the results of the runs. On the left the force of the plate over the shortening, both relative to
the classical buckling load; on the right the whole cylinder at the end of the path with the
median imperfection, with the displacement enlarged. Needs matplotlib and numpy.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--imperfection", type=float, nargs="+", default=[0.03, 0.1, 0.3],
                   help="amplitudes relative to the thickness")
    p.add_argument("--scale", type=float, help="factor on the displacement in the picture")
    p.add_argument("--out", type=Path, help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --length 100")
    a = p.parse_args()
    if a.no_run and a.example:
        p.error("--no-run takes no options for the example")
    for name in ("--imperfection", "--out"):
        if name in a.example:
            p.error(f"{name} is set by this script and cannot follow --")
    a.imperfection = sorted(set(a.imperfection))
    if "--press" not in a.example:
        a.example += ["--press", "5.5"]
    a.out = (a.out or Path("output") / "cylinder_buckling_plot").resolve()
    return a


def run(folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", "cylinder_buckling", "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def read_path(path):
    if not path.exists():
        sys.exit(f"{path} is missing; run without --no-run")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [[float(r[f"{k}_over_classical"]) for r in rows] for k in ("shortening", "force")]


def read_surface(np, path):
    """Points, quadrilaterals and displacement of a legacy VTK file of the example."""
    if not path.exists():
        sys.exit(f"{path} is missing; run without --no-run")
    lines = path.read_text().splitlines()

    def block(keyword):
        i = next(i for i, line in enumerate(lines) if line.startswith(keyword))
        return i + 1, lines[i].split()

    def table(start, count, kind):
        return np.array([line.split() for line in lines[start:start + count]], dtype=kind)

    start, words = block("POINTS")
    count = int(words[1])
    points = table(start, count, float)
    start, words = block("POLYGONS")
    quads = table(start, int(words[1]), int)[:, 1:]
    start, _ = block("VECTORS displacement")
    return points, quads, table(start, count, float)


def draw_cylinder(np, plt, fig, ax, path, scale):
    from matplotlib.colors import LightSource, TwoSlopeNorm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    x, quads, u = read_surface(np, path)
    radial = (x[:, 0] * u[:, 0] + x[:, 1] * u[:, 1]) / np.hypot(x[:, 0], x[:, 1])
    if scale is None:
        # the deepest dent is a tenth of the radius, but nothing is made smaller
        scale = max(1.0, round(0.1 * np.hypot(x[0, 0], x[0, 1]) / np.abs(radial).max(), 1))
    moved = x + scale * u
    # the other three quarters by reflection
    signs = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    faces = np.concatenate([(moved * [a, b, 1])[quads] for a, b in signs])
    values = np.tile(radial[quads].mean(axis=1), 4)
    limit = np.abs(radial).max()
    norm = TwoSlopeNorm(0, -limit, limit)
    colours = plt.get_cmap("RdBu")(norm(values))
    normal = np.cross(faces[:, 2] - faces[:, 0], faces[:, 3] - faces[:, 1])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    # outwards, for the light
    centre = faces.mean(axis=1) * [1, 1, 0]
    normal *= np.sign((normal * centre).sum(axis=1))[:, None]
    light = np.array([0.35, -0.75, 0.55]) / np.linalg.norm([0.35, -0.75, 0.55])
    shade = 0.62 + 0.38 * np.clip(normal @ light, 0, 1)
    colours[:, :3] *= shade[:, None]
    surface = Poly3DCollection(faces, facecolors=colours, edgecolors=colours, lw=0.2)
    ax.add_collection3d(surface)
    lo, hi = faces.min(axis=(0, 1)), faces.max(axis=(0, 1))
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    # a tall cylinder would not fit into the axes with the zoom for a short one
    size = hi - lo
    ax.set_box_aspect(size, zoom=1.25 if size[2] < size[0] else 1.0)
    ax.view_init(elev=22, azim=-60)
    ax.set_axis_off()
    bar = fig.colorbar(plt.cm.ScalarMappable(norm, "RdBu"), ax=ax, shrink=0.55, pad=0.02)
    bar.set_label("radial displacement, mm (inwards < 0)", color=MUTED)
    bar.outline.set_visible(False)
    return scale


def plot(np, plt, a):
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c8c8c8",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titlelocation": "left",
    })
    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.05])
    ax = fig.add_subplot(grid[0])
    ax.axhline(1, color=MUTED, lw=1.2, ls="--")
    ax.annotate("classical load", (1, 1), xycoords=("axes fraction", "data"), xytext=(0, 4),
                textcoords="offset points", ha="right", color=MUTED)
    shades = plt.get_cmap("Blues")(np.linspace(0.95, 0.45, len(a.imperfection)))
    for amplitude, colour in zip(a.imperfection, shades):
        shortening, force = read_path(a.out / f"{amplitude:g}" / "path.csv")
        ax.plot(shortening, force, color=colour, lw=2, label=f"{amplitude:g}")
    ax.set(title="Force of the plate", xlabel="shortening / classical shortening",
           ylabel="force / classical load", ylim=(0, 1.08))
    ax.set_xlim(left=0)
    ax.legend(title="imperfection / thickness", loc="best", frameon=False)

    middle = a.imperfection[len(a.imperfection) // 2]
    ax = fig.add_subplot(grid[1], projection="3d")
    scale = draw_cylinder(np, plt, fig, ax, a.out / f"{middle:g}" / "path.vtk", a.scale)
    ax.set_title(f"End of the path, imperfection {middle:g}, displacement x {scale:g}")
    fig.tight_layout()
    path = a.out / f"cylinder_buckling.{a.format}"
    fig.savefig(path, dpi=140)
    print(f"output  : {path}")


def main():
    a = arguments()
    try:
        import matplotlib
        import numpy as np
    except ImportError:
        sys.exit("needs matplotlib and numpy: python3 -m pip install matplotlib numpy")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not a.no_run:
        for amplitude in a.imperfection:
            run(a.out / f"{amplitude:g}", ["--imperfection", f"{amplitude:g}", *a.example])
    plot(np, plt, a)


if __name__ == "__main__":
    main()
