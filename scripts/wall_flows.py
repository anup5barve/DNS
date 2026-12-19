#!/usr/bin/env python3
"""Step 7 validation: laminar channel (Poiseuille) and lid-driven cavity.

  python3 scripts/wall_flows.py [--build build] [--out output/validation]
                                [--skip-runs] [--cavity-n 128]

1. Channel, inputs/channel.in (Re = U h / nu = 100, walls y = +-1):
   - run to steady state on the tanh grid (ny = 32, beta = 2) and a uniform one;
   - start-up convergence: from rest to nu t / h^2 = 0.1 against the exact
     series solution, ny = 16..128, uniform and tanh.
2. Cavity, inputs/cavity.in on a uniform n x n grid (default 128, Ghia: 129),
   Re = 100, 400, 1000, run to steady state; centreline profiles vs Ghia et al.
   (1982), data/ghia1982_*.csv, and streamlines from the final .vtr.

Plots <out>/channel_profile.png, channel_convergence.png, cavity_profiles.png,
cavity_streamlines.png; prints the observed orders and max deviations from
Ghia (also <out>/cavity_ghia.csv). --skip-runs re-plots existing results.
Needs numpy and matplotlib (no VTK: .vtr files are read by vtr_read()).
"""

import argparse
import csv
import math
import os
import re
import subprocess
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Reference palette (light): categorical slots 1-3, validated all-pairs; neutral
# ink for reference data (exact solution, Ghia).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REYNOLDS = [100, 400, 1000]
# Misprint in Ghia's Table II (v = -0.23827 at x = 0.9063, Re 400: off the smooth
# curve through its neighbours); plotted as x and left out of the deviations.
GHIA_OUTLIERS = {("v", 400): [0.9063]}
CHANNEL_NY = [16, 32, 64, 128]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    })


def run(dns, inp, args):
    cmd = [dns, inp] + [f"{k}={v}" for k, v in args.items()]
    print("$ " + " ".join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print(f"  ({time.time() - t0:.1f} s)", flush=True)


def read_kv(path):
    out = {}
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def read_profiles(path):
    """profiles_file CSV -> {(axis, field): (coord, value)} sorted by coord."""
    prof = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            prof.setdefault((r["axis"], r["field"]), []).append((float(r["coord"]), float(r["value"])))
    return {k: np.array(sorted(v)).T for k, v in prof.items()}


def read_ghia(name):
    with open(os.path.join(ROOT, "data", f"ghia1982_{name}.csv")) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    key = list(rows[0])[0]
    return {c: np.array([float(r[c]) for r in rows]) for c in rows[0]}, key


def vtr_read(path):
    """Minimal reader for the solver's .vtr files (appended raw, UInt64 headers).
    Returns (x, y, z face coordinates, {name: cell array shaped (nz, ny, nx[, nc])})."""
    with open(path, "rb") as f:
        data = f.read()
    head_end = data.index(b"<AppendedData")
    head = data[:head_end].decode()
    start = data.index(b"_", head_end) + 1
    endian = "<" if 'byte_order="LittleEndian"' in head else ">"
    ext = [int(v) for v in re.search(r'WholeExtent="([^"]+)"', head).group(1).split()]
    n = [ext[1] - ext[0], ext[3] - ext[2], ext[5] - ext[4]]
    arrays = {}
    for m in re.finditer(r'<DataArray type="(Float32|Float64)" Name="([^"]+)"'
                         r'(?: NumberOfComponents="(\d+)")? format="appended" offset="(\d+)"', head):
        dt = np.dtype(endian + ("f8" if m.group(1) == "Float64" else "f4"))
        off = start + int(m.group(4))
        nbytes = int(np.frombuffer(data, dtype=endian + "u8", count=1, offset=off)[0])
        arrays[m.group(2)] = (np.frombuffer(data, dtype=dt, count=nbytes // dt.itemsize, offset=off + 8),
                              int(m.group(3) or 1))
    x, y, z = (arrays.pop(c)[0] for c in "xyz")
    cells = {}
    for name, (a, nc) in arrays.items():
        shape = (n[2], n[1], n[0]) + ((nc,) if nc > 1 else ())
        cells[name] = a.reshape(shape)
    return x, y, z, cells


def order(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


# ---- channel ---------------------------------------------------------------------

def channel_dir(out):
    return os.path.join(out, "runs", "channel")


def channel_runs(dns, out):
    d = channel_dir(out)
    inp = os.path.join(ROOT, "inputs", "channel.in")
    quiet = {"print_every": 0, "stats_file": "", "vtk_prefix": ""}
    for grid in ["tanh", "uniform"]:
        run(dns, inp, dict(quiet, stretch_y=grid, profiles_file=f"{d}/steady_{grid}_profiles.csv",
                           summary_file=f"{d}/steady_{grid}.txt"))
    # Start-up: nu t / h^2 = 0.1 with nu = 0.01, h = 1.
    for grid in ["uniform", "tanh"]:
        for ny in CHANNEL_NY:
            run(dns, inp, dict(quiet, stretch_y=grid, ny=ny, t_end=10, steady_tol=0, cfl_viscous=2,
                               profiles_file="", summary_file=f"{d}/startup_{grid}_{ny}.txt"))


def channel_plots(out):
    d = channel_dir(out)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    yy = np.linspace(-1, 1, 201)
    a1.plot(1 - yy ** 2, yy, color=INK, lw=1.2, label="exact  U(1 - y²)")
    for c, grid in zip(SERIES, ["tanh", "uniform"]):
        p = read_profiles(f"{d}/steady_{grid}_profiles.csv")
        y, u = p[("y", "u")]
        summ = read_kv(f"{d}/steady_{grid}.txt")
        name = "tanh β = 2" if grid == "tanh" else "uniform"
        if grid == "tanh":
            a1.plot(u, y, "o", ms=4.5, color=c, mec=SURFACE, mew=0.8, label=f"{name}, ny = 32")
        a2.plot(y, u - (1 - y ** 2), "o-", ms=4, lw=1.2, color=c, mec=SURFACE, mew=0.8,
                label=f"{name}  (t = {float(summ['t']):.0f}, steady)")
    a1.set(xlabel="u / U", ylabel="y / h", title="Steady laminar channel, Re = Uh/ν = 100")
    a1.legend(loc="center left")
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set(xlabel="y / h", ylabel="u − exact", title="Discrete steady error, ny = 32")
    a2.legend(loc="lower center")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "channel_profile.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.4))
    print("channel start-up (nu t/h^2 = 0.1) vs exact series:")
    for c, grid in zip(SERIES, ["uniform", "tanh"]):
        e2 = [float(read_kv(f"{d}/startup_{grid}_{n}.txt")["err_l2"]) for n in CHANNEL_NY]
        em = [float(read_kv(f"{d}/startup_{grid}_{n}.txt")["err_max"]) for n in CHANNEL_NY]
        name = "tanh β = 2" if grid == "tanh" else "uniform"
        ax.loglog(CHANNEL_NY, e2, "o-", color=c, mec=SURFACE, mew=1, label=f"{name}, L2")
        ax.loglog(CHANNEL_NY, em, "s--", color=c, mec=SURFACE, mew=1, lw=1.5, label=f"{name}, max")
        print(f"  {grid:8s} L2  " + " ".join(f"{e:.2e}" for e in e2) +
              "  orders " + " ".join(f"{o:.2f}" for o in order(e2)))
        print(f"  {grid:8s} max " + " ".join(f"{e:.2e}" for e in em) +
              "  orders " + " ".join(f"{o:.2f}" for o in order(em)))
    ref = np.array(CHANNEL_NY, float)
    ax.loglog(ref, 0.5 * e2[0] * (ref[0] / ref) ** 2, color=INK2, lw=1, ls=":", label="slope 2")
    ax.set(xlabel="ny", ylabel="velocity error", title="Channel start-up vs exact, νt/h² = 0.1")
    ax.set_xticks(CHANNEL_NY, [str(n) for n in CHANNEL_NY])
    ax.minorticks_off()
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "channel_convergence.png"), dpi=150)
    plt.close(fig)


# ---- cavity ----------------------------------------------------------------------

def cavity_prefix(out, re_, n):
    return os.path.join(out, "runs", "cavity", f"re{re_}_n{n}")


def cavity_runs(dns, out, n):
    inp = os.path.join(ROOT, "inputs", "cavity.in")
    for re_ in REYNOLDS:
        pre = cavity_prefix(out, re_, n)
        run(dns, inp, {"nu": 1.0 / re_, "nx": n, "ny": n, "stretch_x": "uniform", "stretch_y": "uniform",
                       "print_every": 0, "stats_file": pre + "_stats.csv", "summary_file": pre + ".txt",
                       "profiles_file": pre + "_profiles.csv", "vtk_prefix": pre})


def last_vtr(pre):
    d, base = os.path.split(pre)
    files = sorted(f for f in os.listdir(d) if re.fullmatch(re.escape(base) + r"_\d+\.vtr", f))
    return os.path.join(d, files[-1])


def cavity_plots(out, n):
    gu, ku = read_ghia("u")
    gv, kv = read_ghia("v")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    rows = []
    print(f"cavity {n}x{n} vs Ghia et al. (1982), max |deviation| at the tabulated points:")
    for c, re_ in zip(SERIES, REYNOLDS):
        pre = cavity_prefix(out, re_, n)
        p = read_profiles(pre + "_profiles.csv")
        summ = read_kv(pre + ".txt")
        y, u = p[("y", "u")]
        x, v = p[("x", "v")]
        du = np.interp(gu[ku], y, u) - gu[f"re{re_}"]
        dv = np.interp(gv[kv], x, v) - gv[f"re{re_}"]
        bad = np.isin(gv[kv], GHIA_OUTLIERS.get(("v", re_), []))
        dv = dv[~bad]
        rows.append([re_, n, summ.get("t"), summ.get("steady"), f"{abs(du).max():.4f}",
                     f"{abs(dv).max():.4f}", f"{np.sqrt((du ** 2).mean()):.4f}", f"{np.sqrt((dv ** 2).mean()):.4f}"])
        print(f"  Re {re_:5d}: u {abs(du).max():.4f}  v {abs(dv).max():.4f}   (rms {rows[-1][6]}, {rows[-1][7]};"
              f" t = {float(summ['t']):.1f}, steady = {summ.get('steady')})")
        a1.plot(u, y, color=c, lw=1.8, label=f"Re {re_}")
        a2.plot(x, v, color=c, lw=1.8, label=f"Re {re_}")
        lab = "Ghia et al. 1982" if re_ == REYNOLDS[0] else None
        a1.plot(gu[f"re{re_}"], gu[ku], "o", ms=5, mfc="none", mec=INK, mew=1.1, label=lab)
        a2.plot(gv[kv][~bad], gv[f"re{re_}"][~bad], "o", ms=5, mfc="none", mec=INK, mew=1.1, label=lab)
        if bad.any():
            a2.plot(gv[kv][bad], gv[f"re{re_}"][bad], "x", ms=6, color=INK, mew=1.2,
                    label="Ghia misprint (excluded)")
    a1.set(xlabel="u", ylabel="y", title="u on the vertical centreline x = 0.5")
    a2.set(xlabel="x", ylabel="v", title="v on the horizontal centreline y = 0.5")
    a1.legend(loc="upper left")
    a2.legend(loc="lower left")
    fig.suptitle(f"Lid-driven cavity, {n}×{n} uniform, central2 / RK3", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cavity_profiles.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(out, "cavity_ghia.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["re", "n", "t", "steady", "max_dev_u", "max_dev_v", "rms_dev_u", "rms_dev_v"])
        w.writerows(rows)

    # Streamlines from the final snapshot (uniform grid: cell centres are regular).
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, re_ in zip(axes, REYNOLDS):
        x, y, _, cells = vtr_read(last_vtr(cavity_prefix(out, re_, n)))
        vel = cells["velocity"][0]
        xc, yc = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
        u, v = vel[..., 0], vel[..., 1]
        # Stream function psi = int u dy from the bottom wall (psi = 0 on all walls).
        dy = np.diff(y)[:, None]
        psi = np.cumsum(u * dy, axis=0) - 0.5 * u * dy
        lv = np.concatenate([np.linspace(psi.min(), 0, 12)[:-1], np.geomspace(1e-6, max(psi.max(), 2e-6), 6)])
        ax.contour(xc, yc, psi, levels=np.unique(lv), colors=INK2, linewidths=0.8, linestyles="solid")
        ax.contourf(xc, yc, np.hypot(u, v), levels=20, cmap="Blues", alpha=0.55)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), title=f"Re {re_}", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.grid(False)
    fig.suptitle(f"Lid-driven cavity streamlines (ψ contours) over speed |u|, {n}×{n}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cavity_streamlines.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "validation"))
    ap.add_argument("--skip-runs", action="store_true")
    ap.add_argument("--cavity-n", type=int, default=128)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    dns = os.path.join(os.path.abspath(a.build), "dns")
    if not a.skip_runs:
        channel_runs(dns, out)
        cavity_runs(dns, out, a.cavity_n)
    style()
    channel_plots(out)
    cavity_plots(out, a.cavity_n)
    print("plots in " + os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
