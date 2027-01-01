#!/usr/bin/env python3
"""Run the example extrusion and plot the temperature in bar and die, pressure
and friction along the bar, and the force over the way of the ram.

Usage, from any folder:

    python3 scripts/plot/extrusion.py                          # the default, about a minute
    python3 scripts/plot/extrusion.py -- --initial-temperature 1200 --angle 30
                                                               # options after -- go to the example
    python3 scripts/plot/extrusion.py --no-run                 # plot the last run again
    python3 scripts/plot/extrusion.py --no-run --out FOLDER    # results of --out of the example

Without a real GPU add `-- --cpu`: a software driver is several times slower than the processor.

Writes extrusion.png to output/extrusion_plot or the folder of --out, next to the results of the
run. Needs matplotlib and numpy.
"""

import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository

from rolling_contact import (  # the script next to this one
    AXIS, FRICTION, GRID, INK, PRESSURE, ROLL, SHADES, SOFT, STRIP, arguments, mesh, run, style,
    table,
)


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
    history, contact = table(folder / "history.csv"), table(folder / "contact.csv")
    ram = [0.0, *history["ram_mm"]]
    peak = history["force_N"].index(max(history["force_N"])) + 1
    shown = [0, peak, len(files) - 1]
    states = [mesh(files[i], np) for i in shown]

    figure = plt.figure(figsize=(12, 11.5))
    grid = figure.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.15])
    # the first block of the mesh is the bar, which shares no nodes with the die
    quads = states[0][2]
    highest = np.maximum.accumulate(quads.max(axis=1))
    first = 1 + int(np.argmax(quads[1:].min(axis=1) > highest[:-1]))
    parts = {"bar": slice(0, first), "die": slice(first, None)}
    means = [s[3][quads].mean(axis=1) for s in states]
    limits = {b: (min(m[p].min() for m in means), max(m[p].max() for m in means))
              for b, p in parts.items()}
    low = min(s[1].min() for s in states)
    high = max(s[1].max() for s in states)
    axes = []
    for row, (i, state, mean) in enumerate(zip(shown, states, means)):
        ax = figure.add_subplot(grid[row, :])
        axes.append(ax)
        radius, along = state[0], state[1]
        maps = {}
        for body, part in parts.items():
            shade = SHADES["strip" if body == "bar" else "roll"]
            for side in (1, -1):  # the lower half is the mirror image
                corners = np.stack([along[quads[part]], side * radius[quads[part]]], axis=-1)
                maps[body] = PolyCollection(
                    corners, array=mean[part], edgecolors="#ffffff", linewidths=0.15,
                    cmap=LinearSegmentedColormap.from_list(body, shade), clim=limits[body],
                )
                ax.add_collection(maps[body])
        what = ["start", "largest force", "end"][row]
        style(ax, f"Temperature, {what}: ram {ram[i]:.1f} mm",
              "position along the axis (mm)" if row == 2 else "", "radius (mm)")
        ax.set_xlim(low - 1, high + 1)
        ax.set_ylim(-20, 20)
        ax.set_yticks([-20, -10, 0, 10, 20], ["20", "10", "0", "10", "20"])
        ax.set_aspect("equal")
    for i, (body, cells) in enumerate(maps.items()):
        inset = axes[1].inset_axes([1.03 + 0.13 * i, 0.02, 0.016, 0.85])
        bar = figure.colorbar(cells, cax=inset)
        inset.set_title(f"{body}, °C", loc="left", fontsize=9, color=SOFT)
        inset.tick_params(colors=SOFT, length=0)
        bar.outline.set_visible(False)

    at = contact["y_mm"]
    force = [f / 1e3 for f in history["force_N"]]
    panels = [
        ("Contact stress, end", "position along the axis (mm)", "MPa", at,
         [("pressure", contact["pressure_MPa"], PRESSURE),
          ("friction", contact["friction_MPa"], FRICTION)]),
        ("Surface temperature, end", "position along the axis (mm)", "°C", at,
         [("bar", contact["bar_C"], STRIP), ("die", contact["die_C"], ROLL)]),
        ("Force of the ram", "way of the ram (mm)", "kN", history["ram_mm"],
         [("force", force, INK)]),
    ]
    for i, (title, xlabel, ylabel, xs, curves) in enumerate(panels):
        ax = figure.add_subplot(grid[3, i])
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
    a = arguments("extrusion", __doc__)
    if not a.no_run:
        run("extrusion", a.out, a.example)
    plot(a.out, a.out / f"extrusion.{a.format}")


if __name__ == "__main__":
    main()
