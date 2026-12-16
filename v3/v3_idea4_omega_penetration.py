"""v3 idea 4: omega_e(psi) from the RMF that actually penetrates (on top of idea 3).

Ideas 1-3 assume the RMF fills the plasma uniformly (full penetration). Here the n = 1 RMF vector potential A_z(r, z)
solves the linear skin-effect problem at the slip frequency, in the frame of the electrons:
    (1/r)(r A')' - A/r^2 + A_zz + i mu0 sigma (omega - omega_e(psi)) A = 0,   sigma = n e^2 / (m_e nu_e)
on the whole domain (sigma = 0 outside the plasma), with A = B_w r far away (Robin condition for the n = 1 vacuum field
at r = 31.5 cm). NumericalRMF (Milroy 1999 model) found Q-REX far below the Hall-penetration threshold, so the linear
skin effect is the right limit. The torque per unit slip becomes a = 1/2 sigma |A|^2 instead of 1/2 sigma B_w^2 r^2,
then omega_e(psi) = omega <a>/<a + b> on each flux surface as in idea 3. B_w (vacuum) from the power balance.

Run:  python v3/v3_idea4_omega_penetration.py   ->  v3/v3_idea4_omega_penetration.pdf
"""
import numpy as np
import v3_core as c
import v3_plots as vp

v2, prev, st = vp.solve_idea(4)

sig_slip = st["sig"] * np.maximum(st["w_rmf"] - st["we"], 0)
delta = np.sqrt(2 / (c.mu0 * np.maximum(sig_slip, 1e-30)))          # local skin depth at the slip frequency
Bl = vp.rmf_ratio(st)
p_abs = st["a"] * (st["w_rmf"] - st["we"]) * st["w_rmf"]               # absorbed power density [W/m^3]
frac_out = np.sum((p_abs * c.Vcv)[c.Rvn > 0.12]) / np.sum(p_abs * c.Vcv)
# same density and B_w as idea 4, but uniform RMF: how much does screening alone change the drive?
unif = c.solve({**c.IDEAS[4], "rmf": "uniform", "power_balance": False, "B_w": st["B_w"]})
print(c.summary(unif, "idea 4 without screening, same B_w"))

text = f"""Idea 4: omega_e(psi) from the RMF that penetrates (on top of idea 3)

Model
  - The RMF vector potential A_z(r, z) (n = 1) solves the linear skin-effect problem at the slip frequency, sigma = n e^2/(m_e nu_e),
    on the whole domain with the vacuum field B_w r far away (v3_core.penetration). Exact in vacuum (checked to 1e-13).
  - Torque per unit slip a = 1/2 sigma |A|^2, then omega_e(psi) on each flux surface as in idea 3; the slip couples back into sigma (w - w_e).
  - B_w (vacuum) from the power balance, peak density as before.

Results (idea 3 -> idea 4)
  - Skin depth at the slip frequency on the axis: {100 * delta[0, 0]:.1f} cm, against 15.75 cm of radius: the RMF is screened from the core.
    The local RMF amplitude falls to {np.nanmin(Bl):.2f} of the vacuum value; {100 * frac_out:.0f}% of the RMF power is absorbed beyond r = 12 cm.
  - omega_e/omega: {st['we'].min() / st['w_rmf']:.4f} in the core to {st['we'].max() / st['w_rmf']:.3f} at the edge (idea 3: {prev['we'].min() / prev['w_rmf']:.4f} to {prev['we'].max() / prev['w_rmf']:.3f}).
    The edge electrons are driven much harder, because the same power is absorbed in a thin layer.
  - B_w (vacuum) needed to deliver the power: {1e4 * st['B_w']:.2f} G (idea 3: {1e4 * prev['B_w']:.2f} G). The field inside is weaker, so the
    antenna must provide more. At the RMF current of shot 4931 (about 1.5 G), this density cannot be sustained (idea 5).
  - Ip {prev['Ip']:.0f} -> {st['Ip']:.0f} A, Bz(0,0) {prev['Bz0']:.1f} -> {st['Bz0']:.1f} G, drop at the sensor {-st['dBz_sensor']:.1f} G. Still no reversal.
  - Same density and B_w without screening (uniform RMF): Ip = {unif['Ip']:.0f} A and P_rmf = {unif['P_rmf'] / 1e3:.1f} kW, against {st['P_rmf'] / 1e3:.1f} kW
    with screening. That run reverses the field (Bz(0,0) = {unif['Bz0']:.1f} G, Phi_trap = {1e6 * unif['Phi']:.1f} uWb), but the plasma would have to
    absorb {unif['P_rmf'] / st['P_rmf']:.0f} times the power. Screening cuts the absorbed power and moves the drive to the edge.
  - Te {st['Te']:.2f} eV, share of grad p held by the neutrals {st['drag_frac']:.2f}.
"""
title = (f"v3 idea 4: $\\omega_e(\\psi)$ from the penetrated RMF (skin effect at the slip). B$_0$ = 17.9 G, Ar 50 mTorr, "
         f"n$_{{max}}$ = {st['n_O']:.3g} m$^{{-3}}$, T$_e$ = {st['Te']:.2f} eV, B$_\\omega$ (vacuum) = {1e4 * st['B_w']:.2f} G")

with vp.idea_pdf(__file__, 4, text, title, st, v2, prev) as pdf:
    fig, gs = vp.new_page(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    vp.field_map(ax, Bl, "cividis", 0, 1, "Local RMF amplitude / vacuum value", psi=st["psi"], color="w")
    ax.set_ylabel("z (cm)")
    pmax = np.log10(p_abs.max())
    vp.field_map(fig.add_subplot(gs[0, 1]), np.log10(np.maximum(p_abs, p_abs.max() * 1e-4)), "inferno", pmax - 3, pmax,
                 "Absorbed RMF power density, log$_{10}$ (W/m$^3$)")
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(100 * c.rv, Bl[:, 0], color=vp.C_NEW, label="|A|/(r B$_\\omega$), midplane")
    ax.plot(100 * c.rv, np.minimum(delta[:, 0] / c.Rv, 3), color="#dc2626", label="skin depth / R$_v$")
    ax.axhline(1, color="0.7", lw=0.7)
    ax.set(xlabel="r (cm), midplane", title="Screening of the RMF"); ax.legend(frameon=False); ax.grid(alpha=0.3)
    lines = [(prev, "idea 3", dict(color=vp.C_PREV, ls="-.")), (st, "idea 4", dict(color=vp.C_NEW))]
    ax = fig.add_subplot(gs[1, 0])
    vp.rotation_profile(ax, [(prev, "idea 3 (uniform RMF)", dict(color=vp.C_PREV, ls="-.", marker=".")),
                             (st, "idea 4 (penetrated RMF)", dict(color=vp.C_NEW, marker=".")),
                             (v2, "v2", dict(color=vp.C_V2, ls="--"))])
    ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 1])
    vp.midplane(ax, lines + [(unif, "idea 4 without screening", dict(color="0.5", ls=":"))], "Jt", xlim=(0, 17))
    ax.legend(frameon=False)
    ax = fig.add_subplot(gs[1, 2])
    vp.midplane(ax, lines + [(vp.vacuum(st), "vacuum", dict(color=vp.C_VAC, ls="--"))], "Bz")
    ax.axhline(0, color="0.7", lw=0.7); ax.legend(frameon=False)
    vp.save_page(pdf, fig, "v3 idea 4: RMF screening by the plasma and its effect on the rotation and the current")
