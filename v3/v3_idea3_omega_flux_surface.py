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
import v3_core as c
import v3_plots as vp

v2, prev, st = vp.solve_idea(3)

# local (pointwise) torque balance, for comparison with the flux-surface average
n_v = st["n"][:c.nr_v, :c.nz_v]
a, b = st["a"], c.me * n_v * (st["nu_en"] + st["nu_ei"]) * c.Rvn**2
w_loc = st["w_rmf"] * a / np.where(a + b > 0, a + b, 1)
w_loc[0] = w_loc[1]
spread = np.sqrt(np.sum((w_loc - st["we"]) ** 2 * c.Vcv * n_v) / np.sum(st["we"] ** 2 * c.Vcv * n_v))
Jt_v = np.abs(st["Jt"][:c.nr_v, :c.nz_v])
out8 = 1 - np.sum(Jt_v[c.Rvn < 0.08]) / np.sum(Jt_v)          # share of the current beyond r = 8 cm

text = f"""Idea 3: omega_e(psi) from the torque balance on each flux surface (on top of idea 2)

Model
  - omega_e(psi) = omega <a>/<a + b> on each flux surface (40 bins of equal volume), instead of one value for the whole plasma.
    a = 1/2 sigma B_w^2 r^2 is the RMF drive per unit slip, b = m_e n nu_e r^2 the friction per unit omega_e.
  - Electrons on a surface rotate together (isorotation), so U = (1/T) Int omega_e dpsi and the drift-diffusion stays symmetric.
  - B_w from the power balance and the peak density as in idea 2.

Results (idea 2 -> idea 3)
  - omega_e/omega now ranges {st['we'].min() / st['w_rmf']:.4f} (centre, dense) to {st['we'].max() / st['w_rmf']:.4f} (edge), against a single {prev['we'].max() / prev['w_rmf']:.4f}.
    In the dense centre nu_ei reaches {st['nu_ei'].max():.1e} 1/s, {st['nu_ei'].max() / st['nu_en']:.1f} times nu_en = {st['nu_en']:.1e} 1/s, so gamma and the rotation drop there.
  - The current moves outward: {100 * out8:.0f}% of sum|J| is beyond r = 8 cm. Ip {prev['Ip']:.0f} -> {st['Ip']:.0f} A, Bz(0,0) {prev['Bz0']:.1f} -> {st['Bz0']:.1f} G.
  - B_w from the power balance {1e4 * prev['B_w']:.2f} -> {1e4 * st['B_w']:.2f} G. Te {st['Te']:.2f} eV. Still no field reversal.
  - The local torque balance (each point on its own) differs from the flux-surface value by {100 * spread:.0f}% (density-weighted rms), so
    imposing isorotation matters: along a surface the drive and the friction are not in balance point by point.
  - Share of grad p held by the neutrals: {st['drag_frac']:.2f}.
"""
title = (f"v3 idea 3: $\\omega_e(\\psi)$ from the torque balance on each flux surface. B$_0$ = 17.9 G, Ar 50 mTorr, "
         f"n$_{{max}}$ = {st['n_O']:.3g} m$^{{-3}}$, T$_e$ = {st['Te']:.2f} eV, B$_\\omega$ = {1e4 * st['B_w']:.2f} G (power balance)")

with vp.idea_pdf(__file__, 3, text, title, st, v2, prev) as pdf:
    fig, gs = vp.new_page(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    vp.rotation_profile(ax, [(st, "idea 3, flux-surface balance", dict(marker="o", ms=3, color=vp.C_NEW)),
                             (prev, "idea 2, one value", dict(color=vp.C_PREV, ls="-."))])
    ax.plot(100 * c.r_vol(st["psi"], st["psi"][:c.nr_v, 0]), w_loc[:, 0] / st["w_rmf"], color="0.5", ls=":", label="local balance, midplane")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[0, 1])
    vp.field_map(ax, w_loc / st["w_rmf"], "viridis", 0, w_loc.max() / st["w_rmf"],
                 "Local torque balance $\\omega a/(a+b)$, point by point", psi=st["psi"], color="w")
    ax.set_ylabel("z (cm)")
    vp.field_map(fig.add_subplot(gs[0, 2]), (w_loc - st["we"]) / st["w_rmf"], "RdBu_r", -0.03, 0.03,
                 f"Local minus flux-surface $\\omega_e/\\omega$ (rms {100 * spread:.0f}%)", psi=st["psi"])
    ax = fig.add_subplot(gs[1, 0])
    rr = 100 * c.rv
    ax.semilogy(rr, a[:, 0] / np.maximum(a[:, 0] + b[:, 0], 1e-300), color="#16a34a", label="a/(a+b): drive share")
    ax.semilogy(rr, (st["nu_en"] + st["nu_ei"][:, 0]) / st["nu_en"], color="#7c3aed", label="$\\nu_e/\\nu_{en}$")
    ax.set(xlabel="r (cm), midplane", title="Why the centre rotates slower: e-i friction"); ax.legend(frameon=False); ax.grid(alpha=0.3, which="both")
    lines = [(prev, "idea 2", dict(color=vp.C_PREV, ls="-.")), (st, "idea 3", dict(color=vp.C_NEW))]
    ax = fig.add_subplot(gs[1, 1])
    vp.midplane(ax, lines, "Jt", xlim=(0, 17)); ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 2])
    vp.midplane(ax, lines, "n"); ax.legend(frameon=False)
    vp.save_page(pdf, fig, "v3 idea 3: flux-surface torque balance against the single value of idea 2 and the point-by-point balance")
