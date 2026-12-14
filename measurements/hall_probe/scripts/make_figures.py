"""Figures for the Hall probe / bias field article.

Usage: python make_figures.py <hs_calib_dir> <repo_measurements_dir> <out_dir>
  hs_calib_dir:  '2026-12-02 - HS calib' (DC folders hs_calib_data_{x,y,z} and the AC folder)
  measurements:  repository measurements/ folder (bias_coils/, shots/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler
from scipy.optimize import least_squares
from scipy.stats import linregress

calib, meas, out = (Path(p) for p in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
ac = calib / "2026-12-02 - Hall Probe Calibration AC"

matplotlib.rcParams.update({
    "axes.prop_cycle": cycler("color", "krbgcmy"),
    "axes.unicode_minus": False,
    "errorbar.capsize": 2,
    "font.family": "serif",
    "font.serif": "cmr10",
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 9,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "lines.linewidth": 0.8,
    "lines.markersize": 4,
    "lines.markerfacecolor": "w",
    "xtick.direction": "in", "xtick.top": True, "xtick.minor.visible": True,
    "ytick.direction": "in", "ytick.right": True, "ytick.minor.visible": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL, WIDE = 3.4, 7.0          # single-column and two-column widths [in]
colors = dict(zip("xyz", "krb"))


def save(fig, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- DC calibration
R_shunt = 0.5
hh = {"X": ("hs_calib_data_x", 1.110), "Y": ("hs_calib_data_y", 1.383), "Z": ("hs_calib_data_z", 0.963)}

# (a) one raw run: X coil at 15 V
df = pd.read_csv(calib / "hs_calib_data_x" / "15v.csv")
I = df.Vr / R_shunt
on = df.Vr > df.Vr.max() / 2
t1, t2 = df.t[on].min(), df.t[on].max()
m_on = (t1 + 0.1 < df.t) & (df.t < t2 - 0.1)
m_off = (df.t < t1 - 0.1) | (t2 + 0.1 < df.t)
fig, (a0, a1) = plt.subplots(2, 1, figsize=(COL, 2.9), sharex=True, gridspec_kw=dict(hspace=0.08))
a0.plot(df.t, I, "k")
a0.set_ylabel("$I_\\mathrm{HH}$ (A)")
for ax in (a0, a1):
    ax.axvspan(t1 + 0.1, t2 - 0.1, color="r", alpha=0.08, lw=0)
    for a, b in ((df.t.min(), t1 - 0.1), (t2 + 0.1, df.t.max())):
        ax.axvspan(a, b, color="b", alpha=0.08, lw=0)
for p, c in zip(("HS_x", "HS_y", "HS_z"), "krb"):
    v = 1e3 * df[p]
    a1.plot(df.t, v, color=c, label=f"$V_{p[-1]}$")
    for m in (m_on, m_off):
        a1.hlines(v[m].mean(), df.t[m].min(), df.t[m].max(), color=c, ls="--", lw=0.8)
a1.set_xlabel("$t$ (s)")
a1.set_ylabel("$V$ (mV)")
a1.legend(loc="center", ncol=3, bbox_to_anchor=(0.5, 0.55))
a1.set_xlim(df.t.min(), df.t.max())
save(fig, "dc_calib_raw")

# (b) Delta V vs B for each coil, all three sensors
fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.3), gridspec_kw=dict(wspace=0.32))
rows = []
for ax, (coil, (folder, k)) in zip(axs, hh.items()):
    s = pd.read_csv(calib / folder / "Summary_calib.csv")
    B = s.delta_B_avg / 100       # uT -> G
    for p, c in zip(("HS_x", "HS_y", "HS_z"), "krb"):
        y = s[f"{p}_avg"]
        r = linregress(B, y)
        ax.errorbar(B, y, yerr=s[f"{p}_std"], fmt="o", color=c, ms=3,
                    label=f"$V_{p[-1]}$: {r.slope:.1f} mV/G")
        bb = np.linspace(B.min(), B.max(), 2)
        ax.plot(bb, r.intercept + r.slope * bb, color=c, lw=0.6)
        rows.append(dict(coil=coil, sensor=p, slope_mV_per_G=r.slope, err=r.stderr, R2=r.rvalue**2))
    ax.set_xlabel(f"$B_{coil.lower()}$ (G)")
    ax.set_title(f"{coil} coil ($k$ = {k:.3f} G/A)", fontsize=9)
    ax.legend(loc="upper left", handletextpad=0.2)
axs[0].set_ylabel("$\\Delta V$ (mV)")
save(fig, "dc_calib_fits")

# ---------------------------------------------------------------- AC response
fig, (a0, a1) = plt.subplots(2, 1, figsize=(COL, 3.2), sharex=True, gridspec_kw=dict(hspace=0.08))
facs = pd.read_csv(ac / "Calibration_factors_AC.csv")
dc_gain = {"X": 71.23, "Y": 68.07, "Z": 67.96}
for (coil, probe), c in zip((("X", "bdot_x"), ("Y", "bdot_z"), ("Z", "bdot_y")), "krb"):
    f = facs[(facs.coil == coil) & (facs.probe == probe)].sort_values("f_fit (Hz)")
    sig = f["f_fit (Hz)"] < 40e3        # above, the gain is at the pickup floor and the phase is meaningless
    a0.errorbar(f["f_fit (Hz)"] / 1e3, f["gain (mV/G)"], yerr=f["gain err (mV/G)"], fmt="o-", color=c, ms=2.5,
                lw=0.5, label=f"$B_{coil.lower()}$")
    ph = np.degrees(np.unwrap(np.radians(f["phase (deg)"][sig])))
    a1.errorbar(f["f_fit (Hz)"][sig] / 1e3, ph, yerr=f["phase err (deg)"][sig], fmt="o-",
                color=c, ms=2.5, lw=0.5)
    a0.axhline(dc_gain[coil], color=c, ls=":", lw=0.6)
a0.axvline(11.2, color="grey", lw=0.5, ls="--")
a1.axvline(11.2, color="grey", lw=0.5, ls="--")
a0.set_xscale("log")
a0.set_yscale("log")
a0.set_ylabel("$|S|$ (mV/G)")
a1.set_ylabel("$\\arg S$ (deg)")
a1.set_xlabel("$f$ (kHz)")
a1.set_ylim(-200, 20)
a1.set_yticks([-180, -90, 0])
a0.legend(loc="lower left")
a0.set_ylim(0.1, 200)
save(fig, "ac_response")

# ---------------------------------------------------------------- rotamak DC example (shot 4931, before RMF)
sh = pd.read_csv(meas / "shots" / "4931_249.3kHz_43dc_50mTorr_ds2000.csv")
t = 1e3 * sh.t_s
m = t < 90
w_off, w_on = (t < 15), (t >= 40) & (t < 80)
B_off, B_on = sh.hs_y[w_off].mean(), sh.hs_y[w_on].mean()
fig, ax = plt.subplots(figsize=(COL, 1.9))
ax.plot(t[m], sh.hs_y[m], "k.-", ms=2, lw=0.5)
ax.axvspan(0, 15, color="b", alpha=0.08, lw=0)
ax.axvspan(40, 80, color="r", alpha=0.08, lw=0)
ax.hlines(B_off, 0, 15, color="b", ls="--")
ax.hlines(B_on, 40, 80, color="r", ls="--")
ax.annotate(f"$\\bar B_y$ = {B_off:.2f} G", (2, B_off - 5), color="b", fontsize=7.5)
ax.annotate(f"$\\bar B_y$ = {B_on:.1f} G\n$\\Delta B_y$ = {B_on - B_off:.1f} G", (45, B_on + 4), color="r", fontsize=7.5)
ax.set_xlim(0, 90)
ax.set_xlabel("$t$ (ms)")
ax.set_ylabel("$B_y$ (G)")
save(fig, "rotamak_dc_example")

# ---------------------------------------------------------------- bias field, B vs z
sys.dont_write_bytecode = True
mu0 = 4e-7 * np.pi
z_in, z_out = 0.4843 / 2, 0.5240 / 2
R_out = 1.090 / (2 * np.pi)


def coil_axis(u, R_in, R_o):
    return u * np.log((R_o + np.hypot(R_o, u)) / (R_in + np.hypot(R_in, u)))


def B_per_I(zp, tc, N, z_mid):
    R_in, hc, s = R_out - tc, z_out - z_in, zp - z_mid
    B = 0.0
    for z1, z2 in ((z_in, z_out), (-z_out, -z_in)):
        B += coil_axis(z2 - s, R_in, R_out) - coil_axis(z1 - s, R_in, R_out)
    return 1e4 * mu0 * N / (tc * hc) / 2 * B


d = pd.read_csv(meas / "bias_coils" / "Battery_summary.csv")
d["n"] = d.folder.str.split().str[0].astype(int)
zp, BI, sBI = d.z / 100, d.B_per_I_G_per_A, d.B_per_I_std_G_per_A
res = least_squares(lambda p: (B_per_I(zp, *p) - BI) / sBI, x0=(0.017, 160, 0.60))
tc, N, z_mid = res.x
print(f"fit: t = {100*tc:.2f} cm, N = {N:.1f}, z_mid = {100*z_mid:.2f} cm, B/I(0) = {B_per_I(z_mid, *res.x):.3f} G/A")
zz = np.linspace(0.08, 1.02, 400)

fig, axs = plt.subplots(3, 1, figsize=(COL, 4.6), sharex=True,
                        gridspec_kw=dict(hspace=0.08, height_ratios=(2.2, 1.6, 0.9)))
for n, c in zip(range(1, 6), "krbgc"):
    s = d[d.n == n]
    Im = s.I_avg_A.mean()
    zc = 100 * (s.z / 100 - z_mid)
    axs[0].errorbar(zc, s.B_G, yerr=s.B_std_G, fmt="o", color=c, ms=2.5, label=f"{n} bat., {Im:.2f} A")
    axs[0].plot(100 * (zz - z_mid), Im * B_per_I(zz, *res.x), color=c, lw=0.6)
    axs[1].errorbar(zc, s.B_per_I_G_per_A, yerr=s.B_per_I_std_G_per_A, fmt="o", color=c, ms=2.5)
    axs[2].plot(zc, s.B_per_I_G_per_A - B_per_I(s.z / 100, *res.x), "o", color=c, ms=2.5)
axs[1].plot(100 * (zz - z_mid), B_per_I(zz, *res.x), "k", lw=0.8, label="uniform-$J$ model")
for ax in axs:
    for zf in (z_in, z_out):
        for sgn in (-1, 1):
            ax.axvline(100 * sgn * zf, color="grey", lw=0.4, ls=":")
axs[2].axhline(0, color="grey", lw=0.5)
axs[0].set_ylabel("$B_z$ (G)")
axs[1].set_ylabel("$B_z/I$ (G/A)")
axs[2].set_ylabel("res. (G/A)")
axs[2].set_xlabel("$z$ (cm)")
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.8, handletextpad=0.2)
axs[1].legend(loc="upper left")
axs[0].set_xlim(100 * (zz[0] - z_mid), 100 * (zz[-1] - z_mid))
save(fig, "bias_field_vs_z")

pd.DataFrame(rows).to_csv(out / "dc_calib_fits.csv", index=False)
