#!/usr/bin/env python3
"""Run the example rolling_contact and plot the temperature around the gap, pressure and
friction along the contact, and force and temperatures over the way of the roll.

Usage, from any folder:

    python3 scripts/plot/rolling_contact.py                          # the default, about 2 minutes
    python3 scripts/plot/rolling_contact.py -- --initial-temperature 1100 --friction 0.4
                                                                     # options after -- go to the example
    python3 scripts/plot/rolling_contact.py --no-run                 # plot the last run again
    python3 scripts/plot/rolling_contact.py --no-run --out FOLDER    # results of --out of the example

Without a real GPU add `-- --cpu`: a software driver is several times slower than the processor.

Writes rolling_contact.png to output/rolling_contact_plot or the folder of --out, next to the
results of the run. Needs matplotlib and numpy.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRIP, ROLL, PRESSURE, FRICTION = "#f47230", "#257de0", "#00b894", "#6a4ce2"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# one hue for each body, light to dark: their temperatures are too far apart for one scale
SHADES = {
    "strip": ["#fde3d5", "#f9b591", "#f47230", "#bf4b12", "#7a2c06"],
    "roll": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
}


def arguments(name, text):
    """Of the script for this example, with `text` as its help."""
    p = argparse.ArgumentParser(
        description=text, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, default=Path("output") / f"{name}_plot",
                   help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --friction 0.4")
    a = p.parse_args()
    if a.no_run and a.example:
        p.error("--no-run takes no options for the example")
    if "--out" in a.example:
        p.error("--out cannot follow --")
    a.out = a.out.resolve()
    return a


def run(name, folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", name, "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def table(path):
    """Columns of a CSV file."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def mesh(path, np):
    """Deformed nodes, quadrilaterals and temperature at the nodes, from a VTK file."""
    words = path.read_text().split()

    def numbers(start, count):
        return np.array(words[start:start + count], dtype=float)

    i = words.index("POINTS")
    n = int(words[i + 1])
    x = numbers(i + 3, 3 * n).reshape(n, 3)
    i = words.index("CELLS")
    cells = int(words[i + 1])
    quads = numbers(i + 3, 5 * cells).astype(int).reshape(cells, 5)[:, 1:]
    # "VECTORS name type", and "FIELD name 1", "name components nodes type"
    x += numbers(words.index("displacement") + 2, 3 * n).reshape(n, 3)
    i = words.index("nodal_temperature", words.index("nodal_temperature") + 1)
    return x[:, 0], x[:, 1], quads, numbers(i + 4, n)


def style(ax, title, x, y):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(x, color=SOFT)
    ax.set_ylabel(y, color=SOFT)
    ax.tick_params(colors=SOFT, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)


def plot(folder, path):
    try:
        import matplotlib
        import numpy as np
    except ImportError:
        sys.exit("this script needs matplotlib and numpy: pip install matplotlib numpy")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    files = sorted(folder.glob("step_*.vtk"))
    if not files:
        sys.exit(f"no results in {folder}")
    x, y, quads, t = mesh(files[-1], np)
    history, contact = table(folder / "history.csv"), table(folder / "contact.csv")

    figure = plt.figure(figsize=(12, 9.2))
    grid = figure.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax = figure.add_subplot(grid[0, :])
    corners = np.stack([x[quads], y[quads]], axis=-1)
    window = (-32, 24, -0.2, 17)
    centre = corners.mean(axis=1)
    seen = ((centre[:, 0] > window[0] - 2) & (centre[:, 0] < window[1] + 2)
            & (centre[:, 1] < window[3] + 4))
    # the first block of the mesh is the strip, which shares no nodes with the roll
    highest = np.maximum.accumulate(quads.max(axis=1))
    first = 1 + int(np.argmax(quads[1:].min(axis=1) > highest[:-1]))
    strip = np.arange(len(quads)) < first
    maps = {}
    for body, part in (("strip", strip & seen), ("roll", ~strip & seen)):
        maps[body] = PolyCollection(
            corners[part], array=t[quads[part]].mean(axis=1), edgecolors="#ffffff",
            linewidths=0.2, cmap=LinearSegmentedColormap.from_list(body, SHADES[body]),
        )
        ax.add_collection(maps[body])
    style(ax, "Temperature after the last step (upper half of the strip, and the roll)",
          "x (mm), direction of rolling to the right", "y (mm)")
    ax.set_xlim(window[:2])
    ax.set_ylim(window[2:])
    ax.set_aspect("equal")
    for i, (body, cells) in enumerate(maps.items()):
        inset = ax.inset_axes([1.02 + 0.09 * i, 0.08, 0.018, 0.8])
        bar = figure.colorbar(cells, cax=inset)
        inset.set_title(f"{body}, °C", loc="left", fontsize=9, color=SOFT)
        inset.tick_params(colors=SOFT, length=0)
        bar.outline.set_visible(False)

    # only where the bodies touch, and one node more on each side
    closed = [i for i, p in enumerate(contact["pressure_MPa"]) if p > 0]
    part = slice(max(closed[0] - 1, 0), closed[-1] + 2) if closed else slice(None)
    at = contact["x_mm"][part]
    # the force while the roll turns
    pressed = history["way_mm"].count(0.0) - 1
    panels = [
        ("Contact stress on the strip", "x (mm)", "MPa", at,
         [("pressure", contact["pressure_MPa"][part], PRESSURE),
          ("friction", contact["friction_MPa"][part], FRICTION)]),
        ("Surface temperature in the gap", "x (mm)", "°C", at,
         [("strip", contact["strip_C"][part], STRIP), ("roll", contact["roll_C"][part], ROLL)]),
        ("Force of one roll", "way of the roll (mm)", "N per mm of width", history["way_mm"][pressed:],
         [("force", history["force_N_per_mm"][pressed:], INK)]),
    ]
    for i, (title, xlabel, ylabel, xs, curves) in enumerate(panels):
        ax = figure.add_subplot(grid[1, i])
        for label, values, color in curves:
            ax.plot(xs, values, color=color, lw=2, label=label)
        style(ax, title, xlabel, ylabel)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if min(min(v) for _, v, _ in curves) < 0:
            ax.axhline(0, color=AXIS, lw=1)
        else:
            ax.set_ylim(bottom=0)
        if len(curves) > 1:
            ax.legend(frameon=False, labelcolor=INK)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    print(f"wrote {path}")


def main():
    a = arguments("rolling_contact", __doc__)
    if not a.no_run:
        run("rolling_contact", a.out, a.example)
    plot(a.out, a.out / f"rolling_contact.{a.format}")


if __name__ == "__main__":
    main()
