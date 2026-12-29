#!/usr/bin/env python3
"""Plot CSV files of the example triaxial: q over p, q over ea, ev over ea, and ev over p.

Usage, with triaxial.csv, oedometer.csv or path.csv, one or up to five to compare:

    python3 scripts/plot/triaxial_csv.py output/triaxial/triaxial/triaxial.csv
    python3 scripts/plot/triaxial_csv.py a.csv b.csv --labels "OCR 1" "OCR 8" --m 1 --out both.pdf

p is the mean effective pressure, q the axial minus the radial pressure, ea the axial strain and
ev the volume lost, both positive in compression. Circles are the finite elements, lines the exact
solution in the same file, which is that for full drainage if the example ran with --permeability,
and for smooth ends with --rough. Needs matplotlib.
"""

import argparse
import csv
import sys
from pathlib import Path

# told apart also with colour vision deficiency, in this order
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED = "#191919", "#666666"
NAMES = {"p": "p_kpa", "q": "q_kpa", "ea": "ea_percent", "ev": "ev_percent"}
AXES = {"p": "p, kPa", "q": "q, kPa", "ea": "axial strain, %", "ev": "volume lost, %"}
PANELS = [("p", "q", "Stress path"), ("ea", "q", "Deviatoric stress"),
          ("ea", "ev", "Volume"), ("p", "ev", "Compression")]


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("files", type=Path, nargs="+", help="CSV files, at most five")
    p.add_argument("--labels", nargs="+", help="names for the legend; default the files")
    p.add_argument("--out", type=Path,
                   help="file to write, png, pdf or svg; default beside the first CSV file")
    p.add_argument("--no-exact", action="store_true", help="without the exact solution")
    p.add_argument("--log", action="store_true", help="p on a logarithmic axis over the volume")
    p.add_argument("--m", type=float, help="draw the line q = M p + k in the stress path")
    p.add_argument("--k", type=float, default=0.0, help="kPa, for --m; default 0")
    a = p.parse_args()
    if len(a.files) > len(COLOURS):
        p.error(f"at most {len(COLOURS)} files")
    if a.labels and len(a.labels) != len(a.files):
        p.error("--labels needs one name for each file")
    # the shortest names that differ
    a.labels = a.labels or next(
        names for names in ([f.stem for f in a.files], [str(f) for f in a.files])
        if len(set(names)) == len(names) or names == [str(f) for f in a.files])
    a.out = a.out or a.files[0].with_suffix(".png")
    if a.out.suffix not in (".png", ".pdf", ".svg"):
        p.error("--out has to end in .png, .pdf or .svg")
    return a


def read(path):
    """The four quantities and their exact solutions. Empty cells become gaps."""
    try:
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError as e:
        sys.exit(f"{path}: {e.strerror}")
    if not rows:
        sys.exit(f"{path} has no data")
    missing = [c for c in NAMES.values() if c not in rows[0]]
    if missing:
        sys.exit(f"{path} has no column {', '.join(missing)}; is it from the example triaxial?")

    def column(name):
        return [float(r[name]) if r.get(name) else float("nan") for r in rows]

    return ({k: column(c) for k, c in NAMES.items()}, {k: column(f"{k}_exact") for k in NAMES})


def main():
    a = arguments()
    data = [read(f) for f in a.files]
    try:
        import matplotlib
    except ImportError:
        sys.exit("needs matplotlib: python3 -m pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c8c8c8",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
        "axes.axisbelow": True, "axes.titlesize": 11, "axes.titlelocation": "left",
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    for ax, (x, y, title) in zip(axes.flat, PANELS):
        for (computed, exact), colour in zip(data, COLOURS):
            if not a.no_exact:
                ax.plot(exact[x], exact[y], color=colour, lw=2)
            every = max(1, len(computed[x]) // 60)
            line = "-" if a.no_exact else ""
            ax.plot(computed[x], computed[y], line, color=colour, lw=1.2)
            ax.plot(computed[x][::every], computed[y][::every], "o", ms=5, mfc="white",
                    mec=colour, mew=1.4)
        ax.set(title=title, xlabel=AXES[x], ylabel=AXES[y])
        if all(abs(v) < 1e-6 for c, _ in data for v in c[y]):
            ax.set_ylim(-1, 1)  # do not show round-off
    path, compression = axes[0][0], axes[1][1]
    if a.log:
        compression.set_xscale("log")
    # volume lost downwards, as the void ratio
    compression.invert_yaxis()
    path.set_xlim(left=0)
    if a.m:
        end, limits = path.get_xlim()[1], path.get_ylim()
        path.plot([0, end], [a.k, a.m * end + a.k], "--", color=INK, lw=1.2)
        path.set(xlim=(0, end), ylim=limits)

    keys = [Line2D([], [], color=c, lw=2) for c in COLOURS[:len(data)]]
    names = list(a.labels)
    if not a.no_exact:
        keys.append(Line2D([], [], color=MUTED, lw=2))
        names.append("exact solution")
    keys.append(Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=1.4))
    names.append("finite elements")
    if a.m:
        keys.append(Line2D([], [], color=INK, lw=1.2, ls="--"))
        names.append(f"q = {a.m:g} p" + (f" + {a.k:g}" if a.k else ""))
    fig.legend(keys, names, loc="upper center", ncol=min(len(keys), 5), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95 if len(keys) <= 5 else 0.92))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print(f"output  : {a.out}")


if __name__ == "__main__":
    main()
