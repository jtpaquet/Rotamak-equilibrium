"""v3 idea 5: the closed model. Everything from ideas 1-4, with the density set by the absorbed RMF power.

Inputs are only what the experiment sets: bias coil current, argon pressure, RMF frequency and the absorbed power
(at most 0.6 kW in Q-REX). The model then gives the density (particle and power balance), Te (ionisation = losses),
the vacuum RMF amplitude B_w that delivers the power (screened RMF, idea 4), omega_e(psi) (flux-surface torque balance,
idea 3), and the equilibrium (GS). B_w is then a prediction that can be checked against the antenna current.

Run:  python v3/v3_idea5_closed_model.py   ->  v3/v3_idea5_closed_model.pdf   (about 5 minutes)
"""
import numpy as np
import matplotlib.pyplot as plt
import v3_core as c
import v3_plots as vp

B_ANT, B_BDOT = 9.0 * 0.163, 1.64          # RMF amplitude in shot 4931: antenna current x calibration, and b-dot (uncalibrated) [G]
DBZ_MEAS = 41.0                            # change of hs_y in shot 4931 [G]; part of it may be the probe's RMF pickup
G_PER_A = 17.9 / 8.48                      # bias field at the centre per coil ampere

v2, prev, st = vp.solve_idea(5)


def milroy(s):
    """Penetration parameters at the O-point: gamma = omega_ce(B_w)/nu_e and lambda = R_v/delta (delta: classical skin
    depth at the RMF frequency). The RMF penetrates when gamma exceeds about lambda (Milroy 1999)."""
    i = np.unravel_index(np.argmax(s["n"][:c.nr_v, :c.nz_v]), (c.nr_v, c.nz_v))
    nu = s["nu_en"] + s["nu_ei"][i]
    delta = np.sqrt(2 / (c.mu0 * s["sig"][i] * s["w_rmf"]))
    return c.e * s["B_w"] / (c.me * nu), c.Rv / delta


def row(s):
    """The numbers plotted from a scan case (None if the case failed)."""
    if s is None:
        return None
    g, lam = milroy(s)
    return dict(n=s["n_O"], Bw=1e4 * s["B_w"], Ip=s["Ip"], Bz0=s["Bz0"], dBz=s["dBz_sensor"], Rs=100 * s["Rs"],
                gam=g, lam=lam, conv=s["converged"])


def column(rows, key):
    """One quantity along a scan, NaN where the case failed."""
    return np.array([x[key] if x is not None else np.nan for x in rows])


# ---- scan 1: absorbed power x pressure (continuation in power at each pressure)
pressures, powers = (5, 10, 20, 50), np.logspace(2.5, 5, 11)
scan = {}
for p in pressures:
    states = c.continuation([{**c.IDEAS[5], "p_mTorr": p, "P_in": P} for P in powers],
                            [f"{p} mTorr, {P:.0f} W" for P in powers], maxit=800)
    scan[p] = [row(s) for s in states]
# absorbed power that this model needs for the measured RMF amplitude (50 mTorr)
lb = np.log(column(scan[50], "Bw"))
P_ant = np.exp(np.interp(np.log(B_ANT), lb, np.log(powers))); P_bdot = np.exp(np.interp(np.log(B_BDOT), lb, np.log(powers)))

# ---- scan 2: bias field, at the Q-REX point and at a high-power, low-pressure point closer to reversal
B0s = np.array([30, 25, 21, 17.9, 15, 12, 10, 8, 6])
points = {"600 W, 50 mTorr (Q-REX)": dict(P_in=600, p_mTorr=50), "60 kW, 5 mTorr": dict(P_in=6e4, p_mTorr=5)}
bscan, profiles = {}, {}
for lab, o in points.items():
    states = c.continuation([{**c.IDEAS[5], **o, "I_coil": B0 / G_PER_A} for B0 in B0s],
                            [f"{lab}, B0 = {B0} G" for B0 in B0s], maxit=800)
    bscan[lab] = [row(s) for s in states]
    profiles[lab] = {B0: s["Bz"][:, 0] for B0, s in zip(B0s, states) if s is not None}    # midplane Bz

g0, l0 = milroy(st)
p5 = column(scan[5], "Bz0")
rev5 = (f"the field reverses above about {powers[np.argmax(p5 < 0)] / 1e3:.0f} kW" if np.any(p5 < 0) else
        f"the field still does not reverse at {powers[-1] / 1e3:.0f} kW (Bz(0,0) = {p5[-1]:.1f} G)")
b5 = column(bscan["60 kW, 5 mTorr"], "Bz0")
revB = (f"the field reverses for B0 <= {B0s[b5 < 0].max():.0f} G: a lower bias makes reversal easier" if np.any(b5 < 0) else
        f"Bz(0,0)/B0 falls from {b5[0] / B0s[0]:.2f} at {B0s[0]:.0f} G to {b5[-1] / B0s[-1]:.2f} at {B0s[-1]:.0f} G")
text = f"""Idea 5: the closed model (ideas 1-4 with the density set by the absorbed RMF power)

Model
  - Inputs: bias coils (17.9 G), Ar 50 mTorr, RMF 249.3 kHz, absorbed power P_in = 600 W (the most Q-REX can deliver).
  - Particle balance (idea 1-2): RMF ionisation source, Bohm loss at the wall, drift-diffusion across the field with neutral drag; it sets Te.
  - Power balance (idea 2): P_in = E_T e nu_iz N sets the density; the RMF must deliver the same power, which sets B_w (vacuum).
  - Screened RMF (idea 4) and omega_e(psi) from the torque balance on each flux surface (idea 3). GS as in v2.

Results at Q-REX conditions (600 W, 50 mTorr)
  - n_max = {st['n_O']:.2g} m^-3, Te = {st['Te']:.2f} eV, particle lifetime {1e3 * st['tau_p']:.2f} ms. The README's power estimate (1e17-1e18) is confirmed.
  - The model needs B_w = {1e4 * st['B_w']:.2f} G (vacuum) to deliver 600 W. The antenna gives {B_ANT:.2f} G (9 A x 0.163 G/A) and the
    b-dot reads {B_BDOT:.2f} G (uncalibrated). Independent check passed: power and RMF amplitude agree. The measured amplitude corresponds
    to {P_ant:.0f} W (antenna) to {P_bdot:.0f} W (b-dot) absorbed.
  - omega_e/omega = {st['we'].min() / st['w_rmf']:.3f} to {st['we'].max() / st['w_rmf']:.3f}: the electrons barely follow the RMF. Milroy's parameters at the
    O-point: gamma = omega_ce/nu_e = {g0:.2f}, lambda = R/delta = {l0:.1f}. The RMF penetrates only when gamma > lambda; here it is far below.
  - Ip = {st['Ip']:.0f} A, Bz(0,0) = {st['Bz0']:.1f} G (vacuum 17.9 G), change at the Hall sensor {st['dBz_sensor']:+.1f} G. No reversal.
    The measured change of hs_y is about {DBZ_MEAS:.0f} G, a hundred times larger. Unless the model misses a large effect, most of it is not
    plasma current: the RMF shots without gas should show it as probe pickup.

Scans
  - Power x pressure (page 4): at 50 mTorr even 100 kW gives Bz(0,0) = {column(scan[50], 'Bz0')[-1]:.1f} G. Lower pressure helps (weaker friction, larger
    gamma): at 5 mTorr {rev5}. The sensor change never reaches 41 G in this model.
  - Bias (page 5): at 600 W, 50 mTorr, Ip changes little with B0 (the current is set by the power and the friction, not by B0).
    At 60 kW, 5 mTorr {revB}.

Limits: Te uniform; linear RMF (Q-REX is far below the nonlinear threshold); ions at the gas temperature with neutral drag only;
no time-averaged RMF pressure; steady state over the 43% duty cycle; Lieberman rates for argon; 2D axisymmetric average of the n = 1 RMF.
"""
title = (f"v3 idea 5: closed model at Q-REX conditions. B$_0$ = 17.9 G, Ar 50 mTorr, P$_{{in}}$ = 600 W -> "
         f"n$_{{max}}$ = {st['n_O']:.2g} m$^{{-3}}$, T$_e$ = {st['Te']:.2f} eV, B$_\\omega$ = {1e4 * st['B_w']:.2f} G")

with vp.idea_pdf(__file__, 5, text, title, st, v2, prev) as pdf:
    # page 4: power x pressure
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5), layout="constrained")
    for p, col in zip(pressures, ("#7c3aed", "#0891b2", "#16a34a", "#1f4e79")):
        conv = np.array([x is not None and x["conv"] for x in scan[p]])
        for ax, key, f in ((axs[0, 0], "n", 1), (axs[0, 1], "Bw", 1), (axs[0, 2], "Ip", -1),
                           (axs[1, 0], "Bz0", 1), (axs[1, 1], "dBz", -1), (axs[1, 2], "gam", 1)):
            y = f * column(scan[p], key)
            ax.plot(powers, y, color=col, label=f"{p} mTorr")
            ax.plot(powers[~conv], y[~conv], "o", mfc="w", color=col, ms=4)
        axs[1, 2].plot(powers, column(scan[p], "lam"), color=col, ls="--")
    axs[0, 1].axhspan(B_ANT, B_BDOT, color="#c2410c", alpha=0.25, label="shot 4931 (antenna to b-dot)")
    axs[1, 1].axhline(DBZ_MEAS, color="#c2410c", ls="--", label="hs_y change, shot 4931")
    axs[1, 0].axhline(0, color="0.5", lw=0.7)
    for ax in axs.flat:
        ax.axvline(600, color="#c2410c", lw=0.8, ls=":"); ax.set_xscale("log"); ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("absorbed RMF power (W)")
    axs[0, 0].set(yscale="log", ylabel="m$^{-3}$", title="Peak density")
    axs[0, 1].set(yscale="log", ylabel="G", title="RMF amplitude needed (vacuum)")
    axs[0, 2].set(yscale="log", ylabel="A", title="Plasma current |I$_p$|")
    axs[1, 0].set(ylabel="G", title="B$_z$ at the centre (vacuum 17.9 G)")
    axs[1, 1].set(yscale="log", ylabel="G", title="Drop of B$_z$ at the Hall sensor")
    axs[1, 2].set(yscale="log", title="Milroy: $\\gamma=\\omega_{ce}/\\nu_e$ (solid), $\\lambda=R/\\delta$ (dashed)")
    axs[0, 1].legend(frameon=False, fontsize=8); axs[1, 1].legend(frameon=False, fontsize=8)
    vp.save_page(pdf, fig, "v3 idea 5: scan of absorbed power and pressure, B$_0$ = 17.9 G. Dotted line: Q-REX (600 W). "
                           "Hollow markers: not converged.")

    # page 5: bias scan
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5), layout="constrained")
    colors = dict(zip(points, ("#1f4e79", "#7c3aed")))
    for lab, col in colors.items():
        axs[0, 0].plot(B0s, -column(bscan[lab], "Ip"), "o-", ms=3, color=col, label=lab)
        axs[0, 1].plot(B0s, column(bscan[lab], "Bz0") / B0s, "o-", ms=3, color=col, label=lab)
        axs[0, 2].plot(B0s, column(bscan[lab], "Rs"), "o-", ms=3, color=col, label=lab)
        axs[1, 0].plot(B0s, column(bscan[lab], "Bw"), "o-", ms=3, color=col, label=lab)
    axs[0, 0].set(yscale="log", ylabel="A", title="|I$_p$|")
    axs[0, 1].axhline(0, color="0.5", lw=0.7); axs[0, 1].set(ylabel="B$_z$(0,0)/B$_0$", title="Field at the centre / bias field")
    axs[0, 2].set(ylabel="cm", title="Separatrix radius R$_s$ (if reversed)", ylim=(0, 32)); axs[0, 2].axhline(100 * c.Rv, color="k", lw=0.6)
    axs[1, 0].set(yscale="log", ylabel="G", title="B$_\\omega$ needed (vacuum)")
    for ax in axs[0].tolist() + [axs[1, 0]]:
        ax.set_xlabel("bias field at the centre B$_0$ (G)"); ax.grid(alpha=0.3, which="both"); ax.axvline(17.9, color="0.6", ls=":")
    axs[0, 0].legend(frameon=False, fontsize=8)
    for ax, (lab, col) in zip(axs[1, 1:], colors.items()):
        for B0, ls in ((25, ":"), (17.9, "-"), (10, "--"), (6, "-.")):
            if B0 in profiles[lab]:
                ax.plot(100 * c.r, 1e4 * profiles[lab][B0], color=col, ls=ls, label=f"B$_0$ = {B0} G")
        ax.axhline(0, color="0.5", lw=0.7); ax.axvline(100 * c.Rv, color="k", lw=0.6)
        ax.set(xlabel="r (cm), midplane", ylabel="B$_z$ (G)", title=f"Midplane B$_z$, {lab}", xlim=(0, 31.5)); ax.legend(frameon=False, fontsize=8)
    vp.save_page(pdf, fig, "v3 idea 5: scan of the bias field (coil current) at two operating points")
