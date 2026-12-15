"""v3 idea 2: better particle sink and source, and the difference from idea 1.

Three changes, applied one after the other so their effect can be seen separately (page 3):
  a. Collisions from argon cross-sections: nu_en = n_n K_el(Te) (Lieberman, Maxwellian, Ramsauer included) instead of
     sigma_en = 1e-19 m^2; lnL from the NRL formula instead of 10. Same rates as the ionisation source.
  b. Sink: Bohm sheath at the wall. The flux into the wall is n u_B, u_B = sqrt(e Te / M), instead of n = 0, so the
     density at the wall is finite (extrapolation length D / u_B ~ 0.2 cm).
  c. Source paid by the RMF: every ion costs E_T(Te) (excitation, ionisation, elastic losses, and the energy the
     electron and ion carry to the wall), and the absorbed RMF power must pay for it. B_w is set by this power balance
     instead of the 5 G placeholder.
Normalisation unchanged: v2's peak density, 1.94e19 m^-3.

Run:  python v3/v3_idea2_source_sink.py   ->  v3/v3_idea2_source_sink.pdf
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c
import v3_plots as vp

v2 = c.load_v2()
steps = [("idea 1", c.IDEAS[1]),
         ("+ argon rates", {**c.IDEAS[1], "collisions": "lieberman"}),
         ("+ Bohm wall", {**c.IDEAS[1], "collisions": "lieberman", "wall": "bohm"}),
         ("+ RMF pays the ionisation\n(= idea 2)", c.IDEAS[2])]
res = []
for name, o in steps:
    res.append(c.solve(o))
    print(c.summary(res[-1], name.replace("\n", " ")))
st, prev = res[-1], res[0]
assert st["P"] == {**c.BASE, **c.IDEAS[2]}

T_ = st["Te"] + st["P"]["Ti_eV"]
text = f"""Idea 2: improve the particle sink and source (on top of idea 1)

Changes (v3_core.py, IDEAS[2])
  a. Collisions from argon cross-sections (Lieberman & Lichtenberg, Maxwellian rates): nu_en = n_n K_el(Te), NRL Coulomb logarithm.
  b. Sink: Bohm sheath at the wall, Gamma = n u_B, instead of n = 0.
  c. Source paid by the RMF: the absorbed RMF power equals E_T(Te) times the ionisation rate. This sets B_w (output).

Results (idea 1 -> idea 2, same peak density {st['n_O']:.3g} m^-3)
  - Te: {prev['Te']:.2f} -> {st['Te']:.2f} eV.  nu_en: {prev['nu_en']:.2e} -> {st['nu_en']:.2e} 1/s (K_el at {st['Te']:.1f} eV is below 1e-19 m^2 x v_e).
  - B_w from the power balance: {1e4 * st['B_w']:.2f} G, instead of the 5 G placeholder. The RMF current in shot 4931 (9.0 A) gives
    about 9.0 x 0.163 = 1.5 G in vacuum (NumericalRMF coil calibration), and the b-dot reads 1.64 G (uncalibrated). Close agreement.
  - With 1.5 G instead of 5 G, gamma drops and w_e/w goes {prev['we'].max() / prev['w_rmf']:.3f} -> {st['we'].max() / st['w_rmf']:.4f}: Ip {prev['Ip']:.0f} -> {st['Ip']:.0f} A.
    Bz(0,0) = {st['Bz0']:.1f} G: no field reversal. The field drops by {-st['dBz_sensor']:.1f} G at the Hall sensor (measured: 41 G, upper bound).
  - The Bohm wall changes little: D/u_B = {st['D'] / np.sqrt(st['Te'] * c.e / c.M_Ar) * 100:.2f} cm, against 16 cm of radius.
  - Power: holding {st['n_O']:.2g} m^-3 costs {st['P_loss'] / 1e3:.1f} kW ({st['E_T']:.0f} eV per ion at Te = {st['Te']:.2f} eV, tau_p = {1e3 * st['tau_p']:.2f} ms).
    The 0.6 kW available would hold about {st['n_O'] * 600 / st['P_loss']:.1e} m^-3 (idea 5).
  - The neutrals still carry {100 * st['drag_frac']:.0f}% of grad p: not a GS equilibrium.

Page 3 shows each step separately; page 4 the differences from idea 1.
"""

out = c.HERE / "v3_idea2_source_sink.pdf"
with PdfPages(out) as pdf:
    vp.text_page(pdf, "v3 idea 2", text)
    title = (f"v3 idea 2: argon rates, Bohm wall, RMF power pays the ionisation. B$_0$ = 17.9 G, Ar 50 mTorr, "
             f"n$_{{max}}$ = {st['n_O']:.3g} m$^{{-3}}$, T$_e$ = {st['Te']:.2f} eV, B$_\\omega$ = {1e4 * st['B_w']:.2f} G (power balance)")
    vp.page1(pdf, st, v2, title, prev=prev, prev_label="idea 1", label="idea 2")
    vp.page2(pdf, st, v2, "v3 idea 2", prev=prev, prev_label="idea 1", label="idea 2")

    # page 3: one change at a time
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    cols = ["#15803d", "#0891b2", "#7c3aed", vp.C_NEW]
    names = [n for n, _ in steps]
    ax = fig.add_subplot(gs[0, 0])
    for s, nm, cl in zip(res, names, cols):
        ax.semilogy(100 * c.rv, s["n"][:c.nr_v, 0], color=cl, label=nm.replace("\n", " "))
    ax.set(xlabel="r (cm), midplane", ylabel="n (m$^{-3}$)", title="Density, midplane"); ax.legend(frameon=False, fontsize=7)
    ax = fig.add_subplot(gs[0, 1])
    for s, nm, cl in zip(res, names, cols):
        ax.plot(100 * c.r, 1e-3 * s["Jt"][:, 0], color=cl)
    ax.plot(100 * c.r, 1e-3 * v2["Jt"][:, 0], color=vp.C_V2, ls="--", label="v2")
    ax.set(xlabel="r (cm), midplane", ylabel="J$_\\theta$ (kA/m$^2$)", title="Current density, midplane", xlim=(0, 17)); ax.legend(frameon=False)
    ax = fig.add_subplot(gs[0, 2])
    for s, nm, cl in zip(res, names, cols):
        ax.plot(100 * c.r, 1e4 * s["Bz"][:, 0], color=cl)
    ax.plot(100 * c.r, 1e4 * v2["Bz"][:, 0], color=vp.C_V2, ls="--"); ax.plot(100 * c.r, 1e4 * res[0]["psi_vac"][:, 0] * 0, color="0.7")
    Bv = np.gradient(st["psi_vac"], c.h, axis=0)[:, 0] / np.where(c.r > 0, c.r, 1); Bv[0] = 2 * st["psi_vac"][1, 0] / c.h**2
    ax.plot(100 * c.r, 1e4 * Bv, color=vp.C_VAC, ls="--", label="vacuum")
    ax.set(xlabel="r (cm), midplane", ylabel="B$_z$ (G)", title="Axial field, midplane"); ax.legend(frameon=False)
    ax = fig.add_subplot(gs[0, 3])
    x = np.arange(len(res))
    for vals, lab, cl, mk in (([s["Te"] for s in res], "T$_e$ (eV)", "#7c3aed", "o"), ([1e4 * s["B_w"] for s in res], "B$_\\omega$ (G)", "#0891b2", "s"),
                              ([100 * s["we"].max() / s["w_rmf"] for s in res], "100 $\\omega_e/\\omega$", "#16a34a", "^")):
        ax.plot(x, vals, marker=mk, color=cl, label=lab)
    ax.set_xticks(x, [n.split("\n")[0] for n in names], rotation=20, fontsize=7.5)
    ax.set(title="T$_e$, B$_\\omega$, rotation per step"); ax.legend(frameon=False); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, 0])
    ax.bar(x, [abs(s["Ip"]) for s in res], color=cols); ax.axhline(abs(v2["Ip"]), color=vp.C_V2, ls="--", label="v2")
    ax.set_xticks(x, [n.split("\n")[0] for n in names], rotation=20, fontsize=7.5); ax.set(ylabel="|I$_p$| (A)", title="Plasma current"); ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(x - 0.2, [s["P_loss"] / 1e3 for s in res], 0.4, color="#dc2626", label="needed by the ionisation")
    ax.bar(x + 0.2, [s["P_rmf"] / 1e3 for s in res], 0.4, color="#2563eb", label="absorbed from the RMF")
    ax.axhline(0.6, color="k", ls=":", label="0.6 kW available"); ax.set_yscale("log"); ax.set_ylim(0.3, 3e3)
    ax.set_xticks(x, [n.split("\n")[0] for n in names], rotation=20, fontsize=7.5); ax.set(ylabel="kW", title="Power balance"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax = fig.add_subplot(gs[1, 2])
    ax.bar(x, [-s["dBz_sensor"] for s in res], color=cols); ax.axhline(-v2["dBz_sensor"], color=vp.C_V2, ls="--", label="v2")
    ax.axhline(41.1, color="m", ls=":", label="measured, shot 4931 (upper bound)")
    ax.set_xticks(x, [n.split("\n")[0] for n in names], rotation=20, fontsize=7.5)
    ax.set(ylabel="G", title="Drop of B$_z$ at the Hall sensor (axis, z = 9.8 cm)"); ax.legend(frameon=False, fontsize=7.5)
    ax = fig.add_subplot(gs[1, 3])
    vp.table(ax, [[nm.replace("\n", " ")] + [f"{s['Te']:.2f}", f"{1e4 * s['B_w']:.2f}", f"{s['Ip']:.0f}", f"{s['Bz0']:.1f}", f"{s['drag_frac']:.2f}"]
                  for nm, s in zip(names, res)], ["step", "Te", "B_w", "Ip", "Bz(0,0)", "drag"])
    fig.suptitle("v3 idea 2: the three changes from idea 1, one at a time (same peak density)", fontsize=10)
    pdf.savefig(fig); plt.close(fig)

    # page 4: maps of the differences from idea 1
    fig, axs = plt.subplots(1, 4, figsize=(14, 6.2), layout="constrained")
    n1, n2 = prev["n"][:c.nr_v, :c.nz_v], st["n"][:c.nr_v, :c.nz_v]
    for ax, F, t, cm, lim in ((axs[0], n2 / n2.max(), "idea 2: n / n$_{max}$", "Blues", (0, 1)),
                              (axs[1], (n2 - n1) / n1.max(), "(n$_2$ $-$ n$_1$) / n$_{1,max}$", "RdBu_r", (-0.3, 0.3)),
                              (axs[2], st["Jt"][:c.nr_v, :c.nz_v] / np.abs(prev["Jt"]).max(), "J$_{\\theta,2}$ / max|J$_{\\theta,1}$|", "RdBu_r", (-1, 1)),
                              (axs[3], st["drag_map"] - prev["drag_map"], "change in the share of $\\nabla$p on the neutrals", "PuOr_r", (-0.5, 0.5))):
        pc = vp.smooth_map(ax, F, cm, *lim)
        ax.contour(vp.X, vp.Zf, vp.full(st["psi"]).T, levels=vp.OPEN_LEVELS[::2], colors="0.4", linewidths=0.4)
        vp.frame(ax); ax.set(title=t, xlabel="r (cm)"); fig.colorbar(pc, ax=ax, shrink=0.6, orientation="horizontal")
    axs[0].set_ylabel("z (cm)")
    fig.suptitle("v3 idea 2 against idea 1: where the density, current and force balance changed", fontsize=10)
    pdf.savefig(fig); plt.close(fig)
print("saved", out)
