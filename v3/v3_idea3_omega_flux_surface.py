"""v3 idea 3: omega_e(psi) from the torque balance on each flux surface (on top of idea 2).

v2 and ideas 1-2 balance the RMF torque against the friction over the whole plasma, which gives one omega_e. Here the
balance is made on each flux surface:
    omega_e(psi) = omega <a>_psi / <a + b>_psi,   a = 1/2 sigma B_w^2 r^2 (RMF drive per unit slip),  b = m_e n nu_e r^2
volume averages over 40 flux-surface bins of equal volume. Locally a/(a+b) = (gamma^2/2)/(1 + gamma^2/2), with
gamma = e B_w / (m_e nu_e), and nu_e = nu_en + nu_ei(n) varies with the density, so omega_e now varies across the
surfaces. omega_e(psi) is a flux function (isorotation), so J x B = -n T grad U stays a gradient, with
U = (1/T) Int omega_e dpsi, and the particle operator stays symmetric. Power balance (B_w) and the normalisation
(v2's peak density) as in idea 2.

Run:  python v3/v3_idea3_omega_flux_surface.py   ->  v3/v3_idea3_omega_flux_surface.pdf
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c
import v3_plots as vp

v2 = c.load_v2()
prev = c.solve(c.IDEAS[2])
st = c.solve(c.IDEAS[3])
print(c.summary(prev, "idea 2")); print(c.summary(st, "idea 3"))

# local (pointwise) torque balance, for comparison with the flux-surface average
n_v = st["n"][:c.nr_v, :c.nz_v]
nu = st["nu_en"] + st["nu_ei"]
a, b = st["a"], c.me * n_v * nu * c.Rvn**2
w_loc = st["w_rmf"] * a / np.where(a + b > 0, a + b, 1)
w_loc[0] = w_loc[1]
spread = np.sqrt(np.sum((w_loc - st["we"]) ** 2 * c.Vcv * n_v) / np.sum(st["we"] ** 2 * c.Vcv * n_v))
# volume-equivalent radius of each flux surface, to read omega_e(psi) as a profile
r_of_psi = lambda p: c.r_vol(st["psi"][:c.nr_v, :c.nz_v], p)
Jc_in = np.sum(np.abs(st["Jt"][:c.nr_v, :c.nz_v][c.Rvn < 0.08])); Jc_all = np.sum(np.abs(st["Jt"][:c.nr_v, :c.nz_v]))

text = f"""Idea 3: omega_e(psi) from the torque balance on each flux surface (on top of idea 2)

Model
  - omega_e(psi) = omega <a>/<a + b> on each flux surface (40 bins of equal volume), instead of one value for the whole plasma.
    a = 1/2 sigma B_w^2 r^2 is the RMF drive per unit slip, b = m_e n nu_e r^2 the friction per unit omega_e.
  - Electrons on a surface rotate together (isorotation), so U = (1/T) Int omega_e dpsi and the drift-diffusion stays symmetric.
  - B_w from the power balance and the peak density as in idea 2.

Results (idea 2 -> idea 3)
  - omega_e/omega now ranges {st['we'].min() / st['w_rmf']:.4f} (centre, dense) to {st['we'].max() / st['w_rmf']:.4f} (edge), against a single {prev['we'].max() / prev['w_rmf']:.4f}.
    In the dense centre nu_ei reaches {st['nu_ei'].max():.1e} 1/s, {st['nu_ei'].max() / st['nu_en']:.1f} times nu_en = {st['nu_en']:.1e} 1/s, so gamma and the rotation drop there.
  - The current moves outward: {100 * (1 - Jc_in / Jc_all):.0f}% of sum|J| is beyond r = 8 cm. Ip {prev['Ip']:.0f} -> {st['Ip']:.0f} A, Bz(0,0) {prev['Bz0']:.1f} -> {st['Bz0']:.1f} G.
  - B_w from the power balance {1e4 * prev['B_w']:.2f} -> {1e4 * st['B_w']:.2f} G. Te {st['Te']:.2f} eV. Still no field reversal.
  - The local torque balance (each point on its own) differs from the flux-surface value by {100 * spread:.0f}% (density-weighted rms), so
    imposing isorotation matters: along a surface the drive and the friction are not in balance point by point.
  - Share of grad p held by the neutrals: {st['drag_frac']:.2f}.
"""

out = c.HERE / "v3_idea3_omega_flux_surface.pdf"
with PdfPages(out) as pdf:
    vp.text_page(pdf, "v3 idea 3", text)
    title = (f"v3 idea 3: $\\omega_e(\\psi)$ from the torque balance on each flux surface. B$_0$ = 17.9 G, Ar 50 mTorr, "
             f"n$_{{max}}$ = {st['n_O']:.3g} m$^{{-3}}$, T$_e$ = {st['Te']:.2f} eV, B$_\\omega$ = {1e4 * st['B_w']:.2f} G (power balance)")
    vp.page1(pdf, st, v2, title, prev=prev, prev_label="idea 2", label="idea 3")
    vp.page2(pdf, st, v2, "v3 idea 3", prev=prev, prev_label="idea 2", label="idea 3")
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(100 * r_of_psi(st["pc"]), st["wc"] / st["w_rmf"], "o-", ms=3, color=vp.C_NEW, label="idea 3, flux-surface balance")
    ax.axhline(prev["we"].max() / prev["w_rmf"], color=vp.C_PREV, ls="-.", label="idea 2, one value")
    ax.plot(100 * r_of_psi(st["psi"][:c.nr_v, 0]), w_loc[:, 0] / st["w_rmf"], color="0.5", ls=":", label="local balance, midplane")
    ax.set(xlabel="volume-equivalent radius of the flux surface (cm)", ylabel="$\\omega_e/\\omega_{RMF}$", title="Electron rotation profile", yscale="log")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs[0, 1])
    pc = vp.smooth_map(ax, w_loc / st["w_rmf"], "viridis", 0, w_loc.max() / st["w_rmf"])
    ax.contour(vp.X, vp.Zf, vp.full(st["psi"]).T, levels=vp.OPEN_LEVELS[::2], colors="w", linewidths=0.4)
    vp.frame(ax); ax.set(title="Local torque balance $\\omega a/(a+b)$, point by point", xlabel="r (cm)", ylabel="z (cm)")
    fig.colorbar(pc, ax=ax, shrink=0.7)
    ax = fig.add_subplot(gs[0, 2])
    pc = vp.smooth_map(ax, (w_loc - st["we"]) / st["w_rmf"], "RdBu_r", -0.03, 0.03)
    ax.contour(vp.X, vp.Zf, vp.full(st["psi"]).T, levels=vp.OPEN_LEVELS[::2], colors="0.4", linewidths=0.4)
    vp.frame(ax); ax.set(title=f"Local minus flux-surface $\\omega_e/\\omega$ (rms {100 * spread:.0f}%)", xlabel="r (cm)")
    fig.colorbar(pc, ax=ax, shrink=0.7)
    ax = fig.add_subplot(gs[1, 0])
    rr = 100 * c.rv
    ax.semilogy(rr, a[:, 0] / np.maximum(a[:, 0] + b[:, 0], 1e-300), color="#16a34a", label="a/(a+b): drive share")
    ax.semilogy(rr, (st["nu_en"] + st["nu_ei"][:, 0]) / st["nu_en"], color="#7c3aed", label="$\\nu_e/\\nu_{en}$")
    ax.set(xlabel="r (cm), midplane", title="Why the centre rotates slower: e-i friction"); ax.legend(frameon=False); ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs[1, 1])
    for s_, lab, col, ls in ((prev, "idea 2", vp.C_PREV, "-."), (st, "idea 3", vp.C_NEW, "-")):
        ax.plot(100 * c.r, 1e-3 * s_["Jt"][:, 0], color=col, ls=ls, label=lab)
    ax.set(xlabel="r (cm), midplane", ylabel="J$_\\theta$ (kA/m$^2$)", title="Current density, midplane", xlim=(0, 17)); ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 2])
    for s_, lab, col, ls in ((prev, "idea 2", vp.C_PREV, "-."), (st, "idea 3", vp.C_NEW, "-")):
        ax.semilogy(100 * c.rv, s_["n"][:c.nr_v, 0], color=col, ls=ls, label=lab)
    ax.set(xlabel="r (cm), midplane", ylabel="n (m$^{-3}$)", title="Density, midplane"); ax.legend(frameon=False)
    fig.suptitle("v3 idea 3: flux-surface torque balance against the single value of idea 2 and the point-by-point balance", fontsize=10)
    pdf.savefig(fig); plt.close(fig)
print("saved", out)
