#!/usr/bin/env python3
"""CPU vs GPU: same runs on two builds of `dns`, compared field by field and timed.

  python3 colab/compare_backends.py --cpu build-cpu --gpu build-cuda [--out DIR] [--quick]

1. Agreement: four short runs on each build (fixed dt, poisson_rtol = 1e-12 so
   the Poisson tolerance does not mask differences):
     tg2d      Taylor-Green 2-D, 64^2, exact solution (also compares err_l2)
     tg3d      Taylor-Green 3-D, 32^3 (and tg3d_pcg: the same with poisson = pcg)
     channel   Poiseuille start-up, tanh-stretched walls, body force
     cavity    lid-driven cavity, 64^2, Re 100
   Poisson: fft (cuFFT vs the built-in CPU FFT) except cavity and tg3d_pcg (PCG).
   The final .vtr fields (velocity, p) are compared: max |gpu - cpu| / max |cpu|.
   Both builds are double precision; reductions sum in a different order, so
   agreement is to round-off amplified by the steps (expect 1e-13..1e-9),
   PASS below 1e-8.
2. Timing: Taylor-Green 3-D (32^3..128^3), 2-D (128^2..512^2) and a tanh
   channel (64..192 x 3/4 n x n). dns measures its own step loop (waiting for
   the GPU) and reports the time per step after the first, so start-up (CUDA
   context, module loading, cuFFT plans, a cold PCG start) is excluded.

Writes <out>/agreement.csv, timing.csv and timing.png; exits 1 if any
agreement check fails. Any two builds work (e.g. OpenMP vs Serial).
"""

import argparse
import csv
import glob
import math
import os
import subprocess
import sys
import time

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from wall_flows import INK, INK2, SERIES, read_kv, style, vtr_read  # noqa: E402

QUIET = {"print_every": 0, "stats_every": 0, "stats_file": "", "profiles_file": "",
         "summary_file": "", "vtk_prefix": "", "steady_tol": 0}
TOL = 1e-8

# name: (input, overrides)
AGREEMENT = {
    "tg2d": ("taylor_green_2d.in", {"nx": 64, "ny": 64, "lz": "2*pi/64", "dt": 0.01, "t_end": 0.5}),
    "tg3d": ("taylor_green_3d.in", {"nx": 32, "ny": 32, "nz": 32, "dt": 0.02, "t_end": 0.4}),
    "tg3d_pcg": ("taylor_green_3d.in", {"nx": 32, "ny": 32, "nz": 32, "dt": 0.02, "t_end": 0.4,
                                        "poisson": "pcg"}),
    "channel": ("channel.in", {"ny": 32, "dt": 0.002, "t_end": 0.4}),
    "cavity": ("cavity.in", {"nx": 64, "ny": 64, "dt": 0.002, "t_end": 0.4}),
}


def binary(build):
    path = os.path.join(os.path.abspath(build), "dns")
    if not os.access(path, os.X_OK):
        sys.exit(f"no dns binary in {build} (build it first)")
    return path


def run(dns, inp, args, log=None):
    cmd = [dns, os.path.join(ROOT, "inputs", inp)] + [f"{k}={v}" for k, v in args.items()]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    if log is not None:
        log.append(r.stdout)
    return elapsed


def banner(dns):
    out = subprocess.run([dns], capture_output=True, text=True).stdout
    return next((l.split(":", 1)[1].strip() for l in out.splitlines() if "backend" in l), "?")


# ---- agreement ---------------------------------------------------------------------

def final_fields(prefix):
    files = sorted(glob.glob(prefix + "_*.vtr"))
    if not files:
        sys.exit(f"no VTK output {prefix}_*.vtr")
    return vtr_read(files[-1])[3]


def agreement(builds, out):
    rows = []
    for name, (inp, over) in AGREEMENT.items():
        fields, summary = {}, {}
        for label, dns in builds.items():
            d = os.path.join(out, "runs", label, name)
            os.makedirs(d, exist_ok=True)
            args = dict(QUIET, **over, poisson_rtol=1e-12, vtk_prefix=os.path.join(d, name),
                        summary_file=os.path.join(d, "summary.txt"))
            run(dns, inp, args)
            fields[label] = final_fields(os.path.join(d, name))
            summary[label] = read_kv(os.path.join(d, "summary.txt"))
        (a, b) = builds  # reference first
        for arr in fields[a]:
            ref, other = fields[a][arr], fields[b][arr]
            scale = float(np.max(np.abs(ref))) or 1.0
            rel = float(np.max(np.abs(other - ref))) / scale
            rows.append({"case": name, "quantity": arr, "rel_diff": rel})
        for key in ("ke", "err_l2"):
            if key in summary[a]:
                x, y = float(summary[a][key]), float(summary[b][key])
                rows.append({"case": name, "quantity": key, "rel_diff": abs(y - x) / abs(x)})
    return rows


# ---- timing --------------------------------------------------------------------------

def timing_cases(quick):
    # (family, n, cells, input, overrides)
    cases = []
    for n in ([32, 64] if quick else [32, 64, 96, 128]):
        cases.append(("3-D", n, n ** 3, "taylor_green_3d.in", {"nx": n, "ny": n, "nz": n}))
    for n in ([128, 256] if quick else [128, 256, 512]):
        cases.append(("2-D", n, n * n, "taylor_green_2d.in",
                      {"nx": n, "ny": n, "nz": 1, "lz": f"2*pi/{n}"}))
    # Channel: x, z periodic (FFT), tanh walls in y; the grid type of a turbulent run.
    for n in ([64] if quick else [64, 128, 192]):
        cases.append(("channel", n, n * (3 * n // 4) * n, "channel.in",
                      {"nx": n, "ny": 3 * n // 4, "nz": n, "lz": "pi", "from_rest": "false"}))
    return cases


def timing(builds, quick, out):
    """dns times its own step loop (GPU synchronised) and writes time_per_step,
    excluding the first step (one-time costs), to the summary file."""
    rows = []
    for fam, n, cells, inp, over in timing_cases(quick):
        for label, dns in builds.items():
            # About 2 s of stepping per run, at least 5 steps after the first.
            steps = 1 + max(5, min(200, int(2e7 / cells * (20 if label == "gpu" else 1))))
            summary = os.path.join(out, "runs", label, f"timing_{fam}_{n}.txt")
            os.makedirs(os.path.dirname(summary), exist_ok=True)
            # Fixed small dt: every step does the same work on both builds.
            args = dict(QUIET, **over, dt=1e-4, t_end=1e9, max_steps=steps, summary_file=summary)
            wall = run(dns, inp, args)
            per_step = float(read_kv(summary)["time_per_step"])
            if not per_step > 0:
                sys.exit(f"bad time_per_step in {summary}")
            rows.append({"family": fam, "n": n, "cells": cells, "backend": label, "steps": steps,
                         "s_per_step": per_step, "process_s": wall})
            print(f"  {fam:7s} {n:4d}  {label:3s}  {per_step * 1e3:9.3f} ms/step  ({steps} steps, "
                  f"process {wall:.1f} s)", flush=True)
    return rows


def plot_timing(rows, builds, out):
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fams = ("3-D", "2-D", "channel")
    dash = {"3-D": "-", "2-D": "--", "channel": ":"}
    marker = {"3-D": "o", "2-D": "s", "channel": "^"}
    labels = list(builds)
    for b, label in enumerate(labels):
        for fam in fams:
            r = [x for x in rows if x["backend"] == label and x["family"] == fam]
            if not r:
                continue
            ax1.plot([x["cells"] for x in r], [x["s_per_step"] * 1e3 for x in r], dash[fam],
                     marker=marker[fam], color=SERIES[b], label=f"{label.upper()} {fam}")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("cells")
    ax1.set_ylabel("wall time per RK3 step (ms)")
    ax1.set_title("Time per step")
    ax1.legend()

    a, b = labels
    for fam in fams:
        ra = {x["cells"]: x["s_per_step"] for x in rows if x["backend"] == a and x["family"] == fam}
        rb = {x["cells"]: x["s_per_step"] for x in rows if x["backend"] == b and x["family"] == fam}
        cells = sorted(set(ra) & set(rb))
        if not cells:
            continue
        sp = [ra[c] / rb[c] for c in cells]
        ax2.plot(cells, sp, dash[fam], marker=marker[fam], color=INK2)
        ax2.annotate(f"{fam}  {sp[-1]:.1f}x", (cells[-1], sp[-1]), textcoords="offset points",
                     xytext=(6, 0), va="center", color=INK, fontsize=9)
    ax2.axhline(1, color=INK2, linewidth=0.8)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax2.set_xlabel("cells")
    ax2.set_ylabel(f"speed-up ({a.upper()} time / {b.upper()} time, log)")
    ax2.set_title(f"{b.upper()} speed-up over {a.upper()}")
    ax2.margins(x=0.25)
    fig.tight_layout()
    path = os.path.join(out, "timing.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu", required=True, help="reference build directory")
    ap.add_argument("--gpu", required=True, help="build directory to compare")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "backends"))
    ap.add_argument("--quick", action="store_true", help="smaller timing sizes")
    ap.add_argument("--skip-timing", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    builds = {"cpu": binary(a.cpu), "gpu": binary(a.gpu)}
    for label, dns in builds.items():
        print(f"{label}: {banner(dns)}")

    print("\nagreement (final fields, max |gpu - cpu| / max |cpu|):")
    agree = agreement(builds, a.out)
    write_csv(os.path.join(a.out, "agreement.csv"), agree)
    ok = True
    for r in agree:
        good = r["rel_diff"] < TOL
        ok &= good
        print(f"  {r['case']:8s} {r['quantity']:9s} {r['rel_diff']:.2e}  {'PASS' if good else 'FAIL'}")

    if not a.skip_timing:
        print("\ntiming (per step, start-up excluded):")
        rows = timing(builds, a.quick, a.out)
        write_csv(os.path.join(a.out, "timing.csv"), rows)
        print(f"plot: {plot_timing(rows, builds, a.out)}")
        print("\nspeed-up (cpu / gpu):")
        for fam in ("3-D", "2-D", "channel"):
            for n in sorted({r["n"] for r in rows if r["family"] == fam}):
                t = {r["backend"]: r["s_per_step"] for r in rows if r["family"] == fam and r["n"] == n}
                print(f"  {fam:7s} {n:4d}: {t['cpu'] / t['gpu']:6.1f}x")

    print("\nall agreement checks PASS" if ok else "\nsome agreement checks FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
