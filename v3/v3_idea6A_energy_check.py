"""v3 idea 6A (candidate): electron energy balance on each flux surface, Te(psi), against idea 5 (uniform Te).

Run:  python v3/v3_idea6A_energy_check.py   ->  v3/v3_idea6A_energy_check.png   (about 1 minute)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import v3_core as c

C5, C6 = "0.45", "#1f4e79"
POINTS = [("600 W, 50 mTorr (Q-REX)", dict(P_in=600, p_mTorr=50), "#1f4e79"), ("6 kW, 50 mTorr", dict(P_in=6e3, p_mTorr=50), "#0891b2"),
          ("600 W, 5 mTorr", dict(P_in=600, p_mTorr=5), "#c2410c"), ("60 kW, 5 mTorr", dict(P_in=6e4, p_mTorr=5), "#7c3aed")]
res = {}
for lab, o, _ in POINTS:
    res[lab] = (c.solve({**c.IDEAS[5], **o}), c.solve({**c.IDEAS["6A"], **o}))
    for k, st in zip((5, "6A"), res[lab]):
        print(f"[{lab}] " + c.summary(st, f"idea {k}") + (f" (+ {st['its_uniform']} uniform-Te iterations first)" if k == "6A" else ""))

q5, q6 = res[POINTS[0][0]]
e6, nO, eg = q6["e6"], q6["n_O"], q6["eg"]
rq, vol = 100 * eg["rvol"], e6["hat_vol"]
# anisotropy check (density-weighted over the vessel)
w = q6["s"] * c.Vcv / np.sum(q6["s"] * c.Vcv)
f, _ = c.eps_c(q6["Te_x"])
nuE = q6["n_n"] * f / (1.5 * q6["Te_x"])                     # collisional energy loss rate per electron [1/s]
Lpar, Lperp = np.sqrt(e6["chi_par"] / nuE), np.sqrt(e6["chi"] / nuE)
chk = (f"x_e = {np.sum(w * e6['xe']):.1f} (n-weighted), chi_par = {np.sum(w * e6['chi_par']):.0f} m$^2$/s, "
       f"chi_perp = {np.sum(w * e6['chi']):.0f} m$^2$/s; nu_E = {np.sum(w * nuE):.1e} s$^{{-1}}$ -> "
       f"L_par = {100 * np.sum(w * Lpar):.0f} cm, L_perp = {100 * np.sum(w * Lperp):.1f} cm")
print(chk)

fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.6), layout="constrained")
# (a) Te(psi) at the four points, idea 5 as a dashed level
ax = axs[0, 0]
for lab, _, col in POINTS:
    s5, s6 = res[lab]
    ax.plot(100 * s6["eg"]["rvol"], s6["Tq"], color=col, lw=1.6, marker=".", ms=3, label=f"{lab}")
    ax.axhline(s5["Te"], color=col, ls="--", lw=0.9)
    ax.axhline(s6["Te"], color=col, ls=":", lw=0.9)
ax.set(xlabel="volume-equivalent radius of the flux surface (cm)", ylabel="T$_e$ (eV)", xlim=(0, 100 * c.Rv),
       title="T$_e$($\\psi$), idea 6A (markers: surfaces at equal particle content)\n"
             "dashed: idea 5 (uniform), dotted: 6A effective T$_e$ (same ionisation)")
ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3)
# (b) energy balance per surface at the Q-REX point, per unit volume
ax = axs[0, 1]
tr = -nO * (e6["cond"] + e6["conv"]) / vol
for y_, lab, col, ls in ((600 * e6["heat"] / vol, "RMF heating a($\\omega-\\omega_e$)$\\omega$", "#c2410c", "-"),
                         (nO * e6["coll"] / vol, "ionisation + excitation + elastic", "#1f4e79", "-"),
                         (nO * e6["wall"] / vol, "energy carried to the wall (7.2 T$_e$)", "#7c3aed", "-"),
                         (tr, "net transport in (conduction + convection)", "#15803d", "--")):
    ax.plot(rq, 1e-3 * y_, color=col, ls=ls, label=lab)
ax.axhline(0, color="0.5", lw=0.6)
ax.set(xlabel="volume-equivalent radius (cm)", ylabel="kW/m$^3$ (flux-surface average)", xlim=(0, 100 * c.Rv),
       title=f"Energy balance per flux surface, Q-REX point\n600 W in = {nO * e6['coll'].sum():.0f} W collisions "
             f"+ {nO * e6['wall'].sum():.0f} W to the wall")
ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3)
# (c) heat flows across the surfaces
ax = axs[0, 2]
rf = 0.5 * (rq[1:] + rq[:-1])
ax.plot(rf, nO * e6["Q_cond"], color="#15803d", label="conducted, $\\chi_\\perp$ = (T$_e$/m$_e\\nu_e$)/(1+x$_e^2$)")
ax.plot(rf, nO * e6["Q_conv"], color="#0891b2", label="convected, (5/2) T$_e\\Gamma_\\psi$")
ax.axhline(0, color="0.5", lw=0.6)
ax.set(xlabel="volume-equivalent radius (cm)", ylabel="W (outward > 0)", xlim=(0, 100 * c.Rv),
       title="Heat flow across the flux surfaces, Q-REX point\n(small next to 600 W: T$_e$ is set almost locally)")
ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3)
ax.text(0.02, 0.03, "Anisotropy check (n-weighted):\n" + chk.replace("; ", "\n"), transform=ax.transAxes, fontsize=7.5, va="bottom")
# (d) density, midplane; (e) J_theta, midplane
for ax, key, sc, unit, ttl in ((axs[1, 0], "n", 1, "m$^{-3}$", "Density, midplane"),
                               (axs[1, 1], "Jt", 1e-3, "kA/m$^2$", "J$_\\theta$, midplane")):
    for lab, _, col in POINTS[:2]:
        s5, s6 = res[lab]
        ax.plot(100 * c.r, sc * s5[key][:, 0], color=col, ls="--", lw=1.0, label=f"idea 5, {lab}")
        ax.plot(100 * c.r, sc * s6[key][:, 0], color=col, lw=1.6, label=f"idea 6A, {lab}")
    ax.axvline(100 * c.Rv, color="k", lw=0.6)
    ax.set(xlabel="r (cm)", ylabel=unit, title=ttl, xlim=(0, 100 * c.Rv)); ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7.5)
axs[1, 0].set_yscale("log"); axs[1, 0].set_ylim(1e16, 3e19)
# (f) Te map with flux surfaces, Q-REX point
ax = axs[1, 2]
X, Zf = 100 * c.Rvn, 100 * c.Zvn
pcm = ax.pcolormesh(X, Zf, q6["Te_x"], shading="gouraud", cmap="inferno")
ax.contour(X, Zf, q6["psi"][:c.nr_v, :c.nz_v], levels=12, colors="w", linewidths=0.4)
ax.contour(X, Zf, q6["n"][:c.nr_v, :c.nz_v] / q6["n_O"], levels=[0.1, 0.5, 0.9], colors="#67e8f9", linewidths=0.8)
fig.colorbar(pcm, ax=ax, label="T$_e$ (eV)")
ax.set(xlabel="r (cm)", ylabel="z (cm)", aspect="equal",
       title="T$_e$(r, z), Q-REX point. White: flux surfaces,\ncyan: n/n$_{max}$ = 0.1, 0.5, 0.9")
s5 = q5
fig.suptitle(f"v3 idea 6A (candidate): electron energy balance, T$_e$($\\psi$). Q-REX point (600 W, Ar 50 mTorr, 17.9 G): "
             f"T$_e$ {q6['Tq'].min():.2f}-{q6['Tq'].max():.2f} eV (idea 5: {s5['Te']:.2f}), n$_{{max}}$ {q6['n_O']:.2g} "
             f"({s5['n_O']:.2g}) m$^{{-3}}$, B$_\\omega$ {1e4 * q6['B_w']:.2f} ({1e4 * s5['B_w']:.2f}) G, I$_p$ {q6['Ip']:.0f} "
             f"({s5['Ip']:.0f}) A, dB$_z$(sensor) {q6['dBz_sensor']:+.1f} ({s5['dBz_sensor']:+.1f}) G", fontsize=10)
out = c.HERE / "v3_idea6A_energy_check.png"
fig.savefig(out, dpi=130)
print("saved", out)
