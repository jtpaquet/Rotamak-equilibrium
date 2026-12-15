"""Figures for the two papers that use the shot data and the v1/v2 equilibria.

Usage: python eq_figs.py <eq.pkl> <measurements_dir> <out_dir>
  eq.pkl: v1/v2 solutions saved by grab.py (runs v1_gs_free_boundary_min.py and v2_gs_free_boundary_omega_const.py)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cycler import cycler

eq, meas, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
matplotlib.rcParams.update({
    "axes.prop_cycle": cycler("color", "krbgcmy"), "axes.unicode_minus": False,
    "font.family": "serif", "font.serif": "cmr10", "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 9, "legend.fontsize": 7.5, "legend.frameon": False,
    "lines.linewidth": 0.9, "lines.markersize": 3,
    "xtick.direction": "in", "xtick.top": True, "xtick.minor.visible": True,
    "ytick.direction": "in", "ytick.right": True, "ytick.minor.visible": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL, WIDE = 3.4, 7.0
z_sensor = 0.098                      # Hall sensor, on the axis, from the midplane [m]


def save(fig, name):
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=200); plt.close(fig)
    print("saved", name)


def shot(n):
    f = next((meas / "shots").glob(f"{n}_*.csv"))
    d = pd.read_csv(f)
    d["t"] = 1e3 * d.t_s
    return d


W_OFF, W_VAC, W_PL = (0, 15), (40, 80), (200, 380)       # ms: offset, bias only, bias + RMF plasma
win = lambda d, w: d[(d.t >= w[0]) & (d.t < w[1])]

# ------------------------------------------------------------------ Hall paper: one discharge, full time
d = shot(4931)
fig, (a0, a1) = plt.subplots(2, 1, figsize=(COL, 2.6), sharex=True, gridspec_kw=dict(hspace=0.08, height_ratios=(1, 1.6)))
a0.plot(d.t, d.I_rog_1_env, "k", label="coil set A")
a0.plot(d.t, d.I_rog_2_env, "r", label="coil set B")
a0.set_ylabel("$I_\\mathrm{RMF}$ (A)")
a0.legend(loc="upper right", ncol=2)
a1.plot(d.t, d.hs_y, "k", lw=0.7)
for w, c in ((W_OFF, "b"), (W_VAC, "r")):
    for ax in (a0, a1):
        ax.axvspan(*w, color=c, alpha=0.1, lw=0)
    s = win(d, w).hs_y
    a1.hlines(s.mean(), *w, color=c, ls="--")
off, vac = win(d, W_OFF).hs_y.mean(), win(d, W_VAC).hs_y.mean()
a1.annotate(f"offset {off:.2f} G", (W_OFF[0] + 2, off + 5), color="b", fontsize=7.5)
a1.annotate(f"bias {vac - off:.1f} $\\pm$ {win(d, W_VAC).hs_y.std():.1f} G", (104, vac + 1), color="r", fontsize=7.5)
a1.set_ylabel("$B_y$ (G)")
a1.set_xlabel("$t$ (ms)")
a1.set_xlim(0, d.t.max())
save(fig, "hall_shot_4931")

# ------------------------------------------------------------------ equilibrium paper: field change at the sensor
fig, ax = plt.subplots(figsize=(COL, 2.1))
for n, c, lab in ((4931, "k", "4931, normal bias"), (4930, "r", "4930, reversed bias")):
    d = shot(n)
    off = win(d, W_OFF).hs_y.mean()
    ax.plot(d.t, d.hs_y - off, c, lw=0.7, label=lab)
    for w in (W_VAC, W_PL):
        ax.hlines(win(d, w).hs_y.mean() - off, *w, color=c, ls="--")
for w, c in ((W_VAC, "b"), (W_PL, "g")):
    ax.axvspan(*w, color=c, alpha=0.08, lw=0)
for tr in (90, 494):
    ax.axvline(tr, color="0.5", lw=0.5, ls=":")
ax.text(97, -27, "RMF on", fontsize=7, color="0.4")
ax.axhline(0, color="0.6", lw=0.4)
ax.set_xlabel("$t$ (ms)")
ax.set_ylabel("$B_y - B_{y,0}$ (G)")
ax.set_xlim(0, 520)
ax.legend(loc="lower right")
save(fig, "eq_sensor_shots")

# ------------------------------------------------------------------ equilibrium paper: flux maps
sol = pickle.load(open(eq, "rb"))
v1, v2 = sol["v1"], sol["v2"]
cases = [("Vacuum", v1["states"][0]), ("Rigid rotor", v1["states"][1]), ("Solov'ev", v1["states"][2]),
         ("$\\omega_e$ from torque balance", v2["states"][1])]
r, z, Rv, Zv = v1["r"], v1["z"], v1["Rv"], v1["Zv"]


def full(F):
    F = np.concatenate([F[:, :0:-1], F], axis=1)
    return np.concatenate([F[:0:-1, :], F], axis=0)


X, Zf = 100 * np.r_[-r[:0:-1], r], 100 * np.r_[-z[:0:-1], z]
fig, axs = plt.subplots(1, 4, figsize=(WIDE, 2.55), sharey=True, gridspec_kw=dict(wspace=0.06))
psi_vac = v1["psi_ext"]
for ax, (title, (_, ps, F)) in zip(axs, cases):
    n = F[0]
    if n.max() > 0:
        im = ax.pcolormesh(X, Zf, full(n / n.max()).T, cmap="Blues", vmin=0, vmax=1, shading="gouraud", rasterized=True)
    lev = np.linspace(ps.min(), psi_vac[-1, 0], 22)
    lev = lev[lev != 0]
    ax.contour(X, Zf, full(ps).T, levels=np.sort(lev), colors="0.25", linewidths=0.35)
    if ps.min() < 0:
        pm = full(ps).T.copy(); pm[:, np.abs(X) < 1.0] = np.nan       # psi = 0 on the axis is not the separatrix
        ax.contour(X, Zf, pm, levels=[0], colors="r", linewidths=1.0)
    ax.add_patch(Rectangle((-100 * Rv, -100 * Zv), 200 * Rv, 200 * Zv, fill=False, lw=0.8, ec="k"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            r0, z0 = sorted((sx * 100 * v1["R_in_c"], sx * 100 * v1["R_out_c"]))[0], sorted((sz * 100 * v1["z_lo_c"], sz * 100 * v1["z_hi_c"]))[0]
            ax.add_patch(Rectangle((r0, z0), 100 * (v1["R_out_c"] - v1["R_in_c"]), 100 * (v1["z_hi_c"] - v1["z_lo_c"]), color="#b45309"))
    ax.plot([0], [100 * z_sensor], marker="v", color="m", ms=4)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlim(-30, 30); ax.set_ylim(-40, 40); ax.set_aspect("equal")
    ax.set_xlabel("$r$ (cm)")
axs[0].set_ylabel("$z$ (cm)")
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01)
cb.set_label("$n/n_\\mathrm{max}$")
save(fig, "eq_flux_maps")

# ------------------------------------------------------------------ equilibrium paper: midplane profiles
fig, axs = plt.subplots(3, 1, figsize=(COL, 4.0), sharex=True, gridspec_kw=dict(hspace=0.08))
styles = [("k", "--"), ("b", "-"), ("r", "-"), ("g", "-")]
for (title, (_, ps, F)), (c, ls) in zip(cases, styles):
    n, Jt, Bz = F
    lab = title
    if n.max() > 0:
        axs[0].plot(100 * r, n[:, 0] / n.max(), color=c, ls=ls, label=lab)
    axs[1].plot(100 * r, 1e4 * Bz[:, 0], color=c, ls=ls, label=lab)
    axs[2].plot(100 * r, 1e-3 * Jt[:, 0], color=c, ls=ls)
for ax in axs:
    ax.axvline(100 * Rv, color="0.6", lw=0.5, ls=":")
axs[1].axhline(0, color="0.6", lw=0.4)
axs[0].set_ylabel("$n/n_\\mathrm{max}$")
axs[1].set_ylabel("$B_z$ (G)")
axs[2].set_ylabel("$J_\\theta$ (kA/m$^2$)")
axs[2].set_xlabel("$r$ (cm), midplane")
axs[1].legend(loc="lower right", fontsize=7)
axs[0].set_xlim(0, 25)
save(fig, "eq_midplane")
