#!/usr/bin/env python3
"""Step 6 validation: Taylor-Green / ABC runs and convergence plots.

  python3 scripts/taylor_green.py [--build build] [--out output/validation]
                                  [--skip-runs] [--skip-convergence]

1. Runs ./dns on inputs/taylor_green_2d.in and inputs/taylor_green_3d.in for
   every time scheme x advection scheme (stats CSVs under <out>/runs/).
2. Runs ./dns_convergence (space, time, space3d studies -> <out>/convergence.csv).
3. Plots <out>/tg2d_ke.png, tg3d_energy.png, convergence.png and prints the
   observed orders.

--skip-* reuse existing CSVs (re-plot only). Needs numpy and matplotlib.
"""

import argparse
import csv
import math
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TIME_SCHEMES = ["rk2", "rk3"]
ADVECTION = ["central2", "upwind1", "quick"]

# Reference palette, light mode: categorical slots 1-3 (validated all-pairs),
# neutral ink for the exact solution and text.
COLOR = {"central2": "#2a78d6", "upwind1": "#eb6834", "quick": "#1baf7a"}
LINESTYLE = {"rk2": (0, (5, 3)), "rk3": "-"}
# RK2 hollow ring, RK3 small dot: coinciding results read as a dot in a ring.
MARKER_SIZE = {"rk2": 8, "rk3": 4.5}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    })


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows


def col(rows, key):
    return [float(r[key]) for r in rows]


def run(cmd):
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def label(ts, adv):
    return f"{adv} / {ts.upper()}"


# ---- runs -----------------------------------------------------------------------

def stats_path(out, case, ts, adv):
    return os.path.join(out, "runs", f"{case}_{ts}_{adv}.csv")


def do_runs(dns, out):
    for case in ["taylor_green_2d", "taylor_green_3d"]:
        for ts in TIME_SCHEMES:
            for adv in ADVECTION:
                run([dns, f"inputs/{case}.in", f"time_scheme={ts}", f"advection={adv}",
                     f"stats_file={stats_path(out, case, ts, adv)}", "print_every=0"])


def plot_tg2d(out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    exact_drawn = False
    for adv in ADVECTION:
        for ts in TIME_SCHEMES:
            rows = read_csv(stats_path(out, "taylor_green_2d", ts, adv))
            t, ke, kex = col(rows, "t"), col(rows, "ke"), col(rows, "ke_exact")
            if not exact_drawn:
                ax1.plot(t, kex, color=INK, lw=1.2, label="exact  $e^{-4\\nu t}/4$", zorder=5)
                exact_drawn = True
            kw = dict(color=COLOR[adv], ls=LINESTYLE[ts], label=label(ts, adv))
            ax1.plot(t, ke, **kw)
            rel = [abs(a / b - 1) for a, b in zip(ke, kex)][1:]
            ax2.plot(t[1:], rel, **kw)
    ax1.set(title="2-D Taylor-Green: kinetic energy", xlabel="t", ylabel="KE")
    ax2.set(title="Relative KE error |KE/KE$_{exact}$ − 1|", xlabel="t", yscale="log")
    ax1.legend(fontsize=8.5, ncol=1)
    fig.suptitle("64 × 64, ν = 0.01 (Re = 100), CFL 0.5 — RK2 (dashed) lies under RK3 (solid): "
                 "the spatial error dominates", color=INK2, fontsize=9.5)
    path = os.path.join(out, "tg2d_ke.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote " + path)


def plot_tg3d(out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for adv in ADVECTION:
        for ts in TIME_SCHEMES:
            rows = read_csv(stats_path(out, "taylor_green_3d", ts, adv))
            t, ke = col(rows, "t"), col(rows, "ke")
            ax1.plot(t, ke, color=COLOR[adv], ls=LINESTYLE[ts], label=label(ts, adv))
    # Energy budget for central2/RK3: -dKE/dt (centred differences) vs dissipation.
    rows = read_csv(stats_path(out, "taylor_green_3d", "rk3", "central2"))
    t, ke, eps = col(rows, "t"), col(rows, "ke"), col(rows, "dissipation")
    tm = [(t[i + 1] + t[i - 1]) / 2 for i in range(1, len(t) - 1)]
    dkdt = [-(ke[i + 1] - ke[i - 1]) / (t[i + 1] - t[i - 1]) for i in range(1, len(t) - 1)]
    ax2.plot(t, eps, color=COLOR["central2"], label="dissipation ν⟨|∇u|²⟩ (discrete)")
    ax2.plot(tm[::4], dkdt[::4], ls="none", marker="o", mfc=SURFACE, mec=INK, mew=1.2, ms=6,
             label="−dKE/dt")
    ax1.set(title="3-D Taylor-Green: kinetic energy", xlabel="t", ylabel="KE")
    ax2.set(title="Energy budget (central2 / RK3)", xlabel="t", ylabel="rate")
    ax1.legend(fontsize=8.5)
    ax2.legend(fontsize=8.5)
    fig.suptitle("32³, ν = 0.01 (Re = 100), CFL 0.5 — no exact solution; RK2 (dashed) lies under RK3. "
                 "Central2 conserves energy, so −dKE/dt = dissipation",
                 color=INK2, fontsize=9.5)
    path = os.path.join(out, "tg3d_energy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote " + path)


# ---- convergence ----------------------------------------------------------------

def slope_guide(ax, x0, x1, y0, p, text):
    """Reference line y ~ x^-p from (x0, y0) to x1, labelled at its end."""
    y1 = y0 * (x1 / x0) ** (-p)
    ax.plot([x0, x1], [y0, y1], color=INK2, lw=1, ls=":")
    ax.annotate(text, (x1, y1), textcoords="offset points", xytext=(4, -2), color=INK2,
                fontsize=8.5)


def orders(xs, ys):
    return [math.log(ys[i] / ys[i + 1]) / math.log(xs[i + 1] / xs[i]) for i in range(len(xs) - 1)]


def plot_convergence(out):
    rows = read_csv(os.path.join(out, "convergence.csv"))
    panels = [
        ("space", "uniform", "2-D TG (translating), uniform: error vs n", "n (cells per direction)"),
        ("space", "stretched", "2-D TG (translating), stretched: error vs n", "n (cells per direction)"),
        ("space3d", "uniform", "3-D ABC flow, uniform: error vs n", "n (cells per direction)"),
        ("time", "uniform", "2-D TG, 32², time error vs steps", "steps to t = 1 (∝ 1/dt)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    print("\nobserved orders (L2 velocity error, successive pairs):")
    for ax, (study, mesh, title, xlabel) in zip(axes.flat, panels):
        sel = [r for r in rows if r["study"] == study and r["mesh"] == mesh]
        if not sel:
            ax.set_visible(False)
            continue
        xkey = "steps" if study == "time" else "n"
        allx, ally = [], []
        series = {}
        for adv in ADVECTION:
            for ts in TIME_SCHEMES:
                s = [r for r in sel if r["advection"] == adv and r["time_scheme"] == ts]
                if not s:
                    continue
                x = [float(r[xkey]) for r in s]
                y = [float(r["err_l2"]) for r in s]
                allx += x
                ally += y
                ax.plot(x, y, color=COLOR[adv], ls=LINESTYLE[ts], marker="o", ms=MARKER_SIZE[ts],
                        mfc=COLOR[adv] if ts == "rk3" else SURFACE, mec=COLOR[adv], mew=1.5,
                        label=label(ts, adv))
                series[(ts, adv)] = (x, y)
                print(f"  {study:7s} {mesh:9s} {ts} {adv:8s}: "
                      + " ".join(f"{o:5.2f}" for o in orders(x, y)))
        ax.set(xscale="log", yscale="log", title=title, xlabel=xlabel, ylabel="L2 velocity error")
        ax.set_xticks(sorted(set(allx)))
        ax.set_xticklabels([str(int(v)) for v in sorted(set(allx))])
        ax.minorticks_off()
        # Each guide starts below the series whose order it shows.
        guides = ([(3, "3rd", ("rk3", "central2")), (2, "2nd", ("rk2", "central2"))]
                  if study == "time" else
                  [(2, "2nd", ("rk3", "central2")), (1, "1st", ("rk3", "upwind1"))])
        for p, txt, key in guides:
            x, y = series[key]
            slope_guide(ax, x[0], x[-1], y[0] * 0.4, p, txt + " order")
        ax.legend(fontsize=8, ncol=1, loc="lower left")
    fig.suptitle("Convergence against exact Navier–Stokes solutions "
                 "(space: fixed CFL 0.25, dt ∝ h; time: same-grid RK3 reference).\n"
                 "Coinciding series overlap (e.g. central2 under quick in time).",
                 color=INK2, fontsize=9.5)
    path = os.path.join(out, "convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote " + path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="build")
    ap.add_argument("--out", default="output/validation")
    ap.add_argument("--skip-runs", action="store_true")
    ap.add_argument("--skip-convergence", action="store_true")
    a = ap.parse_args()
    build = os.path.join(ROOT, a.build)
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    style()

    if not a.skip_runs:
        do_runs(os.path.join(build, "dns"), out)
    if not a.skip_convergence:
        run([os.path.join(build, "dns_convergence"), f"out={out}"])
    plot_tg2d(out)
    plot_tg3d(out)
    plot_convergence(out)


if __name__ == "__main__":
    sys.exit(main())
