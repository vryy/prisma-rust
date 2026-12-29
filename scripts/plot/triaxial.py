#!/usr/bin/env python3
"""Run the example triaxial and plot its results against the exact solutions.

Usage, from any folder:

    python3 scripts/plot/triaxial.py                       # Modified Cam Clay: OCR 1, 2 and 8
    python3 scripts/plot/triaxial.py --casm                # the same with CASM
    python3 scripts/plot/triaxial.py --mohr-coulomb        # cell pressures 50, 100 and 200 kPa
    python3 scripts/plot/triaxial.py --hardening-soil      # the same, or with --ocr several OCR
    python3 scripts/plot/triaxial.py --drained             # with any material
    python3 scripts/plot/triaxial.py --mcc --ocr 1 4 --format pdf
    python3 scripts/plot/triaxial.py --mohr-coulomb --cell-pressure 100 -- --dilatancy 5 --cpu
                                                           # options after -- go to the example
    python3 scripts/plot/triaxial.py --drained -- --permeability 1e-10
    python3 scripts/plot/triaxial.py --drained --path examples/paths/drained.csv
    python3 scripts/plot/triaxial.py --no-run              # plot the results of the last run again

Each run also makes the oedometer test. Writes triaxial.png, and triaxial_pq.png with the stress
paths in the p-q plane, to output/triaxial_plot/<material>, with --drained <material>-drained, or
the folder of --out, next to the results of the runs. Lines are the exact solutions, circles the finite elements.
Needs matplotlib.

With --path, only the triaxial test along the path in this file, for one OCR. Writes path.png to
output/triaxial_plot/<material>-path or <material>-drained-path.
"""

import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# told apart also with colour vision deficiency, in this order
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    soil = p.add_mutually_exclusive_group()
    soil.add_argument("--mcc", action="store_true", help="Modified Cam Clay, the default")
    soil.add_argument("--casm", action="store_true", help="Clay And Sand Model")
    soil.add_argument("--mohr-coulomb", action="store_true")
    soil.add_argument("--hardening-soil", action="store_true")
    water = p.add_mutually_exclusive_group()
    water.add_argument("--undrained", action="store_true", help="triaxial tests, the default")
    water.add_argument("--drained", action="store_true", help="triaxial tests")
    p.add_argument("--ocr", type=float, nargs="+",
                   help="overconsolidation ratios of the triaxial tests, at most five; default "
                   "1 2 8 for Modified Cam Clay and CASM, 1 for hardening soil")
    p.add_argument("--cell-pressure", type=float, nargs="+",
                   help="kPa, of the triaxial tests, at most five; default 100 for Modified Cam "
                   "Clay and CASM, 50 100 200 for the others. Several OCR need one cell pressure")
    p.add_argument("--path", type=Path, help="file with a loading path, see examples/paths")
    p.add_argument("--out", type=Path, help="folder for the results and the plot")
    p.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    p.add_argument("--no-run", action="store_true", help="plot what is in the folder")
    p.add_argument("example", nargs="*", metavar="-- option",
                   help="options for the example, such as --m 1.2")
    a = p.parse_args()
    a.soil = ("mohr-coulomb" if a.mohr_coulomb else
              "hardening-soil" if a.hardening_soil else "casm" if a.casm else "mcc")
    a.critical = a.soil in ("mcc", "casm")  # critical state models
    if a.mohr_coulomb and a.ocr:
        p.error("--ocr is an option of --mcc, --casm and --hardening-soil")
    if a.path:
        if a.cell_pressure or len(a.ocr or [1.0]) > 1:
            p.error("--path takes one --ocr and no --cell-pressure")
        a.path = a.path.resolve()
        a.ocr = a.ocr or [1.0]
    several = a.critical or len(a.ocr or [1.0]) > 1  # OCR, else cell pressures
    a.ocr = sorted(set(a.ocr or ([1.0, 2.0, 8.0] if a.critical else [1.0])))
    a.cell_pressure = sorted(set(a.cell_pressure or ([100] if several else [50, 100, 200])))
    if len(a.ocr) > 1 and len(a.cell_pressure) > 1:
        if not a.critical or "--ocr" in sys.argv:
            p.error("several --ocr need one --cell-pressure")
        a.ocr = [1.0]
    if max(len(a.ocr), len(a.cell_pressure)) > len(COLOURS):
        p.error(f"at most {len(COLOURS)} triaxial tests")
    if a.no_run and a.example:
        p.error("--no-run takes no options for the example")
    if "--rowe" in a.example and not a.path:
        p.error("--rowe has no oedometer test, which this script also runs")
    for name in ("--mcc", "--casm", "--mohr-coulomb", "--hardening-soil", "--undrained", "--drained", "--ocr", "--cell-pressure", "--path", "--out", "--triaxial",
                 "--oedometer"):
        if name in a.example:
            p.error(f"{name} is set by this script and cannot follow --")
    a.out = (a.out or Path("output") / "triaxial_plot" / (
        a.soil + ("-drained" if a.drained else "") + ("-path" if a.path else ""))).resolve()
    return a


def run(folder, options):
    """The example, with its output in run.log in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    command = ["cargo", "run", "--release", "--example", "triaxial", "--", *options]
    command += ["--out", str(folder)]
    print(" ".join(command), flush=True)
    log = folder / "run.log"
    with log.open("w") as f:
        code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        sys.exit(f"the example failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-5:]))


def read(path):
    """Columns of a CSV file. An empty cell, where there is no exact solution, is a gap."""
    if not path.exists():
        sys.exit(f"{path} is missing; run without --no-run")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) if r[k] else float("nan") for r in rows] for k in rows[0]}


def compare(ax, exact, computed, colour, every=1, label=None):
    ax.plot(*exact, color=colour, lw=2, label=label)
    x, y = (v[::every] for v in computed)
    ax.plot(x, y, "o", ms=5.5, mfc="white", mec=colour, mew=1.5)


def failure_line(log):
    """M and k of the line q = M p + k, and of -q = M' p + k' in extension, as the example
    prints them."""
    text = log.read_text() if log.exists() else ""
    value = lambda name: re.search(rf"^failure .*\b{name} = (\d[\d.eE+-]*)", text, re.MULTILINE)
    m, k, m2, k2 = (value(name) for name in ("M", "k", "M'", "k'"))
    if not m:
        sys.exit(f"{log} does not give the failure line; run without --no-run")
    m, k = float(m[1]), float(k[1]) if k else 0.0
    return m, k, float(m2[1]) if m2 else m, float(k2[1]) if k2 else k


def yield_surface(log, soil, m):
    """q over p on the yield surface of a critical state model for its size pc, as (p, q)."""
    if soil == "mcc":
        height = lambda p, pc: m * math.sqrt(max(p * (pc - p), 0))
    else:
        text = log.read_text() if log.exists() else ""
        shape = re.search(r"^soil .*\bn = (\d[\d.eE+-]*), r = (\d[\d.eE+-]*)", text, re.MULTILINE)
        if not shape:
            sys.exit(f"{log} does not give n and r; run without --no-run")
        n, r = float(shape[1]), float(shape[2])
        height = lambda p, pc: m * p * (math.log(pc / p) / math.log(r)) ** (1 / n) if p else 0

    def curve(pc):
        p = [0.5 * pc * (1 - math.cos(math.pi * i / 400)) for i in range(401)]
        return p, [height(p, pc) for p in p]

    return curve


def style(plt):
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c8c8c8",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titlelocation": "left",
    })


def finish(fig, limits, title, path):
    """Title and legend for the whole figure, and the file."""
    from matplotlib.lines import Line2D

    fig.suptitle(title, x=0.065, ha="left", fontsize=13)
    keys = [Line2D([], [], color=MUTED, lw=2),
            Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=1.5)]
    ends, permeable = limits
    limits = ["triaxial: smooth ends"] * ends + ["full drainage"] * permeable
    exact = "exact solution" + (f" ({', '.join(limits)})" if limits else "")
    fig.legend(keys, [exact, "finite elements"], loc="upper right", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=140)
    print(f"output  : {path}")


def plot(plt, triaxial, oedometer, failure, names, limits, path):
    title, line, kind = names
    # Pore pressure and volume, unless they are zero in all tests, and the void ratio
    used = lambda column: any(abs(v) > 1e-3 for t in triaxial.values() for v in t[column])
    water = kind == "Undrained" or used("u_kpa")
    volume = kind == "Drained" or used("ev_percent")
    oedometer_water = any(abs(v) > 0.1 for v in oedometer["u_kpa"])
    count = 3 + water + volume + oedometer_water
    rows = (count + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11, 4.1 * rows), squeeze=False)
    axes = list(axes.flat)
    for ax in axes[count:]:
        ax.remove()
    axes = iter(axes)
    stress, stress_path = next(axes), next(axes)
    over_strain = [(stress, "q", "kpa")]
    if water:
        over_strain.append((next(axes), "u", "kpa"))
        over_strain[-1][0].set(title=f"{kind} triaxial test: excess pore pressure", ylabel="u, kPa")
    if volume:
        over_strain.append((next(axes), "ev", "percent"))
        over_strain[-1][0].set(title=f"{kind} triaxial test: volume", ylabel="volume lost, %")
    void = next(axes)
    for (name, t), colour in zip(triaxial.items(), COLOURS):
        strain = t["ea_percent"]
        every = max(1, len(strain) // 20)
        for ax, y, unit in over_strain:
            computed = t[f"{y}_{unit}"]
            compare(ax, (strain, t[f"{y}_exact"]), (strain, computed), colour, every)
            # below the curve if another one ends closely above it
            column = f"{y}_{unit}"
            ends = [u[column][-1] for u in triaxial.values()]
            size = max(max(u[column]) for u in triaxial.values()) - min(0, *ends)
            below = any(0 < end - computed[-1] < 0.12 * size for end in ends)
            ax.annotate(name, (strain[-1], computed[-1]), xytext=(-2, -16 if below else 7),
                        textcoords="offset points", ha="right")
        compare(stress_path, (t["p_exact"], t["q_exact"]), (t["p_kpa"], t["q_kpa"]),
                colour, every, name)
    m, k = failure[:2]
    end = 1.08 * max(max(t["p_exact"]) for t in triaxial.values())
    stress_path.plot([0, end], [k, m * end + k], "--", color=MUTED, lw=1, label=line)
    stress_path.legend(frameon=False, loc="best", fontsize=9)
    stress.set(title=f"{kind} triaxial test: deviatoric stress", xlabel="axial strain, %",
               ylabel="q, kPa")
    stress_path.set(title=f"{kind} triaxial test: effective stress path", xlabel="p, kPa",
                    ylabel="q, kPa")
    for ax in (stress, stress_path):
        ax.set_ylim(0, 1.12 * ax.get_ylim()[1])
    stress_path.set_xlim(left=0)
    for ax, _, _ in over_strain[1:]:
        ax.set_xlabel("axial strain, %")
        ax.margins(y=0.12)

    s = oedometer["s_kpa"]
    compare(void, (s, oedometer["void_ratio_exact"]), (s, oedometer["void_ratio"]), COLOURS[0])
    void.set_xscale("log")
    ticks = [s[0]]
    while ticks[-1] < max(s) * 0.99:
        ticks.append(2 * ticks[-1])
    while ticks[0] > min(s) * 1.01:
        ticks.insert(0, ticks[0] / 2)
    void.set_xticks(ticks, [f"{t:g}" for t in ticks])
    void.minorticks_off()
    if oedometer_water:
        ax = next(axes)
        ax.plot(oedometer["time_days"], oedometer["u_kpa"], "o-", color=COLOURS[0], lw=1,
                ms=5.5, mfc="white", mew=1.5)
        ax.set(title="Oedometer test: excess pore pressure", xlabel="time, days", ylabel="u, kPa")
    void.set(title="Oedometer test", xlabel="vertical stress, kPa", ylabel="void ratio e")

    finish(fig, limits, title, path)


def plot_pq(plt, triaxial, oedometer, failure, names, surfaces, limits, path):
    """Stress paths with the failure line. `surfaces` are the yield surfaces at the start of the
    critical state models; None for the other materials."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.9))

    # axes first: the yield surface of strongly overconsolidated clay is much larger than the paths
    title, line, kind = names
    m, k, m2, k2 = failure
    p_max = 1.12 * max(v for t in triaxial.values() for v in t["p_exact"] + t["p_kpa"])
    q_max = 1.15 * max(m * p_max / 1.12 + k, *(v for t in triaxial.values()
                                                 for v in t["q_exact"] + t["q_kpa"]))
    left.plot([0, 2 * p_max], [k, 2 * m * p_max + k], "--", color=INK, lw=1.2, label=line)
    for (name, t), surface, colour in zip(triaxial.items(), surfaces or [None] * len(triaxial), COLOURS):
        if surface:
            left.plot(*surface, ":", color=colour, lw=1.5)
        every = max(1, len(t["p_kpa"]) // 20)
        compare(left, (t["p_exact"], t["q_exact"]), (t["p_kpa"], t["q_kpa"]), colour, every,
                name)
    if surfaces:
        left.plot([], [], ":", color=MUTED, lw=1.5, label="yield surface at the start")
    left.set(title=f"{kind} triaxial test", xlabel="p, kPa", ylabel="q, kPa",
             xlim=(0, p_max), ylim=(0, q_max))
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3,
                fontsize=9)

    # p and q from the vertical effective pressure s and K0
    def invariants(k0, water):
        s = [s - u for s, u in zip(oedometer["s_kpa"], water)]
        return ([s * (1 + 2 * k) / 3 for s, k in zip(s, oedometer[k0])],
                [s * (1 - k) for s, k in zip(s, oedometer[k0])])

    p, q = invariants("k0", oedometer["u_kpa"])
    compare(right, invariants("k0_exact", [0] * len(p)), (p, q), COLOURS[0], label="stress path")
    end = 1.08 * max(p)
    right.plot([0, end], [k, m * end + k], "--", color=INK, lw=1.2, label=line)
    if min(q) < 0:
        low = min(end, 1.5 * -min(q) / m2)
        right.plot([0, low], [-k2, -m2 * low - k2], "--", color=MUTED, lw=1.2,
                   label="the same in extension")
    right.axhline(0, color="#c8c8c8", lw=1)
    right.set(title="Oedometer test", xlabel="p, kPa", ylabel="q, kPa", xlim=(0, end))
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                 fontsize=9)
    finish(fig, limits, title + ": stress paths", path)


def plot_path(plt, t, failure, surface, names, limits, path):
    """The test along a path: stress, strain, pressure of the water and volume."""
    title, line, kind = names
    m, k, m2, k2 = failure
    fig, ((plane, strain), (water, volume)) = plt.subplots(2, 2, figsize=(11, 9))
    every = max(1, len(t["q_kpa"]) // 150)
    # The total path, and the effective one unless it is the same
    apart = any(abs(a - b) > 1e-3 for a, b in zip(t["p_total_kpa"], t["p_kpa"]))
    if apart:
        plane.plot(t["p_total_kpa"], t["q_kpa"], color=COLOURS[1], lw=1.5, label="total stress")
    compare(plane, (t["p_exact"], t["q_exact"]), (t["p_kpa"], t["q_kpa"]), COLOURS[0], every,
            "effective stress" if apart else "stress path")
    p_max = 1.12 * max(t["p_total_kpa"] + t["p_kpa"])
    q_low, q_high = min(t["q_kpa"]), max(t["q_kpa"])
    plane.plot([0, 2 * p_max], [k, 2 * m * p_max + k], "--", color=INK, lw=1.2, label=line)
    if q_low < 0:
        plane.plot([0, 2 * p_max], [-k2, -2 * m2 * p_max - k2], "--", color=MUTED, lw=1.2,
                   label="the same in extension")
    if surface:
        p, q = surface
        for sign in (1, -1) if q_low < 0 else (1,):
            plane.plot(p, [sign * q for q in q], ":", color=MUTED, lw=1.5,
                       label="yield surface at the start" if sign > 0 else None)
    height = max(q_high - min(q_low, 0), 1.0)
    plane.set(title=f"{kind} triaxial test along a path", xlabel="p, kPa", ylabel="q, kPa",
              xlim=(0, p_max), ylim=(min(q_low, 0) * 1.12 if q_low < 0 else 0,
                                     q_high + 0.12 * height))
    plane.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                 fontsize=9)
    compare(strain, (t["ea_exact"], t["q_exact"]), (t["ea_percent"], t["q_kpa"]),
            COLOURS[0], every)
    strain.set(title="Deviatoric stress", xlabel="axial strain, %", ylabel="q, kPa")
    compare(water, (t["ea_exact"], t["u_exact"]), (t["ea_percent"], t["u_kpa"]),
            COLOURS[0], every)
    water.set(title="Excess pore pressure", xlabel="axial strain, %", ylabel="u, kPa")
    compare(volume, (t["ea_exact"], t["ev_exact"]),
            (t["ea_percent"], t["ev_percent"]), COLOURS[0], every)
    volume.set(title="Volume", xlabel="axial strain, %", ylabel="volume lost, %")
    for ax, column in ((water, "u_kpa"), (volume, "ev_percent")):
        if all(abs(v) < 1e-3 for v in t[column]):
            ax.set_ylim(-1, 1)  # do not show round-off
    finish(fig, limits, title, path)


def main():
    a = arguments()
    try:
        import matplotlib
    except ImportError:
        sys.exit("needs matplotlib: python3 -m pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # what the exact solution does not have: rough ends, and water that takes time to leave
    def limits_of(logs):
        return [any(text in log for log in logs)
                for text in ("ends      : rough", "leaves through both ends")]

    line = "critical state line, q = M p" if a.critical else "failure line, q = M p + k"
    material = {"mcc": "Modified Cam Clay", "casm": "CASM", "mohr-coulomb": "Mohr-Coulomb",
                "hardening-soil": "Hardening soil"}[a.soil]
    if a.path:
        if not a.no_run:
            run(a.out, [f"--{a.soil}", "--drained" if a.drained else "--undrained", "--path",
                        str(a.path), *([] if a.mohr_coulomb else ["--ocr", f"{a.ocr[0]:g}"]),
                        *a.example])
        t = read(a.out / "path" / "path.csv")
        failure = failure_line(a.out / "run.log")
        surface = None
        if a.critical:
            surface = yield_surface(a.out / "run.log", a.soil, failure[0])(t["pc_exact"][0])
        ocr = "" if a.mohr_coulomb else f", OCR {a.ocr[0]:g}"
        names = (material + ocr, line, "Drained" if a.drained else "Undrained")
        style(plt)
        plot_path(plt, t, failure, surface, names, limits_of([(a.out / "run.log").read_text()]),
                  a.out / f"path.{a.format}")
        return

    # name, folder and options of each triaxial test
    kind = "Drained" if a.drained else "Undrained"
    names = (material, line, kind)
    history = lambda o: [] if a.mohr_coulomb else ["--ocr", f"{o:g}"]
    if len(a.ocr) > 1 or (a.critical and len(a.cell_pressure) == 1):
        p0 = a.cell_pressure[0]
        tests = [(f"OCR {o:g}", a.out / f"ocr_{o:g}", [*history(o), "--cell-pressure", f"{p0:g}"])
                 for o in a.ocr]
    else:
        tests = [(f"{p:g} kPa", a.out / f"p0_{p:g}",
                  [*history(a.ocr[0]), "--cell-pressure", f"{p:g}"]) for p in a.cell_pressure]
    if not a.no_run:
        for _, folder, options in tests:
            run(folder, [f"--{a.soil}", "--triaxial", f"--{kind.lower()}", *options, *a.example])
        options = list(a.example)
        if "--bulk-modulus" in options and "--permeability" not in options:
            i = options.index("--bulk-modulus")  # no pressure in the oedometer, so an error there
            del options[i:i + 2]
        run(a.out, [f"--{a.soil}", "--oedometer", *options])
    # with --triaxial or --oedometer alone the example still uses a subfolder for each test
    triaxial = {name: read(f / "triaxial" / "triaxial.csv") for name, f, _ in tests}
    oedometer = read(a.out / "oedometer" / "oedometer.csv")
    logs = [f / "run.log" for _, f, _ in tests]
    failure = failure_line(logs[0])
    surfaces = None
    if a.critical:
        surface = yield_surface(logs[0], a.soil, failure[0])
        surfaces = [surface(t["pc_exact"][0]) for t in triaxial.values()]
    logs = [log.read_text() for log in [*logs, a.out / "run.log"] if log.exists()]
    limits = limits_of(logs)
    style(plt)
    plot(plt, triaxial, oedometer, failure, names, limits, a.out / f"triaxial.{a.format}")
    plot_pq(plt, triaxial, oedometer, failure, names, surfaces, limits,
            a.out / f"triaxial_pq.{a.format}")


if __name__ == "__main__":
    main()
