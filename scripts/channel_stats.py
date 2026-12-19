#!/usr/bin/env python3
"""Turbulent channel statistics in wall units, from a run's plane averages.

  python3 scripts/channel_stats.py output/retau1000/avg --stats output/retau1000/stats.csv \
      [--lm-mean LM_Channel_1000_mean_prof.dat --lm-fluc LM_Channel_1000_vel_fluc_prof.dat] \
      [--out output/retau1000/plots]

Reads <prefix>_cells.csv / <prefix>_faces.csv (stats/PlaneAverages.hpp), folds the
two channel halves together (U, u'u', v'v', w'w', p'p' symmetric; u'v' antisymmetric),
scales with u_tau from the mean wall shear and writes:
  profiles_plus.csv   y/h, y+, U+, u_rms+, v_rms+, w_rms+, -u'v'+, p_rms+, u skewness/flatness
  channel_mean.png, channel_rms.png, channel_history.png (if matplotlib is available)
and prints a summary (Re_tau, Ub+, centreline U+, near-wall peak of u_rms+).

Reference data (optional): Lee & Moser (2015) profiles from
https://turbulence.oden.utexas.edu (files LM_Channel_<Re>_mean_prof.dat and
LM_Channel_<Re>_vel_fluc_prof.dat; '%' comment lines, columns
y/delta, y+, U+, ... and y/delta, y+, u'u'+, v'v'+, w'w'+, u'v'+, ...).
Numpy only (matplotlib optional).
"""

import argparse
import os
import sys

import numpy as np


def read_csv(path):
    meta, rows, header = {}, [], None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                k, _, v = line[1:].partition("=")
                try:
                    meta[k.strip()] = float(v)
                except ValueError:
                    meta[k.strip()] = v.strip()
            elif header is None:
                header = line.split(",")
            else:
                rows.append([float(x) for x in line.split(",")])
    data = np.array(rows)
    return meta, {name: data[:, i] for i, name in enumerate(header)}


def wall_distance(y, y0, h):
    return np.minimum(y - y0, (y0 + 2 * h) - y)


def read_stats(path):
    """Stats CSV of a (possibly restarted) run: rows by step, the last copy kept."""
    with open(path) as f:
        header = f.readline().strip().split(",")
        rows = {}
        for line in f:
            if line.startswith("step"):
                continue
            vals = line.strip().split(",")
            if len(vals) != len(header):
                continue
            rows[int(vals[0])] = [float(v) for v in vals]
    data = np.array([rows[k] for k in sorted(rows)])
    return {name: data[:, i] for i, name in enumerate(header)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", help="plane_avg_prefix of the run (reads <prefix>_cells.csv, _faces.csv)")
    ap.add_argument("--stats", help="stats_file of the run (Re_tau / Ub history)")
    ap.add_argument("--lm-mean", help="Lee & Moser mean profile file")
    ap.add_argument("--lm-fluc", help="Lee & Moser velocity fluctuation file")
    ap.add_argument("--out", help="output directory [directory of prefix]")
    args = ap.parse_args()

    meta, c = read_csv(args.prefix + "_cells.csv")
    _, fc = read_csv(args.prefix + "_faces.csv")
    out = args.out or os.path.dirname(os.path.abspath(args.prefix))
    os.makedirs(out, exist_ok=True)

    nu, h = meta["nu"], meta["h"]
    ut = meta["u_tau"]
    ret = ut * h / nu
    ny = len(c["y"])
    y0 = fc["y"][0]
    half = ny // 2

    def sym(q, sign=1.0):
        return 0.5 * (q[:half] + sign * q[::-1][:half])

    d = wall_distance(c["y"], y0, h)[:half]
    yp = d * ut / nu
    Up = sym(c["U"]) / ut
    urms = np.sqrt(np.maximum(sym(c["uu"]), 0)) / ut
    vrms_c = np.sqrt(np.maximum(sym(c["vv"]), 0)) / ut  # v at centres (two-point mean)
    wrms = np.sqrt(np.maximum(sym(c["ww"]), 0)) / ut
    uvp = -sym(c["uv"], -1.0) / ut**2
    prms = np.sqrt(np.maximum(sym(c["pp"]), 0)) / ut**2
    skew, flat = sym(c["u_skew"]), sym(c["u_flat"])
    # v'v' at its own (face) points, folded the same way, interpolated to the cell rows
    nf = len(fc["y"])
    df = wall_distance(fc["y"], y0, h)[: nf // 2 + 1]
    vvf = 0.5 * (fc["vv"][: nf // 2 + 1] + fc["vv"][::-1][: nf // 2 + 1])
    vrms = np.sqrt(np.maximum(np.interp(d, df, vvf), 0)) / ut

    # bulk velocity from the cell profile (midpoint rule)
    dy = np.diff(fc["y"])
    ub = np.sum(c["U"] * dy) / (2 * h) / ut

    table = np.column_stack([d / h, yp, Up, urms, vrms, wrms, uvp, prms, skew, flat, vrms_c])
    np.savetxt(os.path.join(out, "profiles_plus.csv"), table, delimiter=",",
               header="y_over_h,y_plus,U_plus,u_rms,v_rms,w_rms,minus_uv,p_rms,u_skew,u_flat,v_rms_centre",
               comments="")
    k = int(np.argmax(urms))
    print(f"samples {int(meta['samples'])}, t = {meta['t_first']:.3f} .. {meta['t_last']:.3f} "
          f"({meta['t_last'] - meta['t_first']:.2f} h/u_tau)")
    print(f"Re_tau {ret:.2f}  (walls: tau {meta['tau_wall_lo']:.5f}, {meta['tau_wall_hi']:.5f};"
          f" imbalance {abs(meta['tau_wall_lo'] - meta['tau_wall_hi']) / (ut * ut):.2%})")
    print(f"Ub+ {ub:.3f}   Uc+ {Up[-1]:.3f}   peak u_rms+ {urms[k]:.3f} at y+ {yp[k]:.1f}")
    print(f"first cell y+ {yp[0]:.3f}")
    print(f"wrote {os.path.join(out, 'profiles_plus.csv')}")

    lm_mean = lm_fluc = None
    if args.lm_mean:
        lm_mean = np.loadtxt(args.lm_mean, comments="%")
    if args.lm_fluc:
        lm_fluc = np.loadtxt(args.lm_fluc, comments="%")
    if lm_mean is not None:
        Uref = np.interp(yp, lm_mean[:, 1], lm_mean[:, 2])
        print(f"U+ vs Lee & Moser: max |diff| {np.max(np.abs(Up - Uref)):.3f}")
    if lm_fluc is not None:
        for name, mine, col in (("u_rms", urms, 2), ("v_rms", vrms, 3), ("w_rms", wrms, 4)):
            ref = np.sqrt(np.interp(yp, lm_fluc[:, 1], lm_fluc[:, col]))
            print(f"{name}+ vs Lee & Moser: max |diff| {np.max(np.abs(mine - ref)):.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no plots")
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.semilogx(yp, Up, "k-", label="DNS")
    yl = np.logspace(0, np.log10(ret), 50)
    ax.semilogx(yl[yl > 20], np.log(yl[yl > 20]) / 0.41 + 5.2, "b--", lw=1, label="log law (0.41, 5.2)")
    ax.semilogx(yl[yl < 12], yl[yl < 12], "g:", lw=1, label="U+ = y+")
    if lm_mean is not None:
        ax.semilogx(lm_mean[1:, 1], lm_mean[1:, 2], "r-", lw=1, alpha=0.7, label="Lee & Moser")
    ax.set_xlabel("y+")
    ax.set_ylabel("U+")
    ax.set_title(f"Re_tau = {ret:.0f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "channel_mean.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for q, lab, col in ((urms, "u'", "C0"), (vrms, "v'", "C1"), (wrms, "w'", "C2"), (uvp, "-u'v'", "C3")):
        ax.semilogx(yp, q, color=col, label=lab + "+")
    if lm_fluc is not None:
        y = lm_fluc[1:, 1]
        for col_i, col in ((2, "C0"), (3, "C1"), (4, "C2")):
            ax.semilogx(y, np.sqrt(lm_fluc[1:, col_i]), color=col, ls="--", lw=1)
        ax.semilogx(y, -lm_fluc[1:, 5], color="C3", ls="--", lw=1)
        ax.plot([], [], "k--", lw=1, label="Lee & Moser")
    ax.set_xlabel("y+")
    ax.set_ylabel("rms, stress (wall units)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "channel_rms.png"), dpi=150)

    if args.stats:
        s = read_stats(args.stats)
        if "re_tau" in s:
            fig, ax = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
            ax[0].plot(s["t"], s["re_tau"])
            ax[0].set_ylabel("Re_tau (instantaneous)")
            ax[1].plot(s["t"], s["ub"])
            ax[1].set_ylabel("Ub / u_tau,nominal")
            ax[1].set_xlabel("t u_tau / h")
            for a in ax:
                a.axvspan(meta["t_first"], meta["t_last"], color="0.9", zorder=0)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "channel_history.png"), dpi=150)
    print(f"plots in {out}")


if __name__ == "__main__":
    sys.exit(main())
