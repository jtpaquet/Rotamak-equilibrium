"""v3 idea 1: particle sink at the wall and particle source from the RMF ionisation.

Change from v2: the density is no longer the Boltzmann factor n_O exp(-lam (psi - psi_O)) with a free amplitude.
It solves the particle balance  div Gamma = n_n K_iz(Te) n,  n = 0 at the wall,  with the drift-diffusion flux
Gamma = -D (grad n + n grad U) that follows from J x B - grad p = M n nu_in u (ions drift through the neutrals).
The lowest eigenvalue gives the ionisation frequency the plasma needs, hence Te. Kept from v2: constant omega_e from
the torque balance over the whole plasma, B_w = 5 G, sigma_en = 1e-19 m^2. Normalisation: the peak density of v2
(1.94e19 m^-3), because v2's trapped flux (22 uWb) has no solution here (page 3).

Run from the repository root or from v3/:  python v3/v3_idea1_particle_balance.py   ->  v3/v3_idea1_particle_balance.pdf
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c
import v3_plots as vp

v2 = c.load_v2()
st = c.solve(c.IDEAS[1])
print(c.summary(st, "idea 1"))

# Density scan at fixed physics: current, trapped flux and power against the peak density.
dens = np.geomspace(1e18, 3e20, 16)
scan, start = [], None
for nO in dens:
    s = c.solve({**c.IDEAS[1], "n_O": nO}, start=start)
    scan.append(s); start = s
Ip = np.array([s["Ip"] for s in scan]); Phi = np.array([s["Phi"] for s in scan])
Bz0 = np.array([s["Bz0"] for s in scan]); Te = np.array([s["Te"] for s in scan])
Pl = np.array([s["P_loss"] for s in scan]); Pr = np.array([s["P_rmf"] for s in scan])
we = np.array([s["we"].max() / s["w_rmf"] for s in scan])
k = np.argmax(np.abs(Ip))
print(f"max |Ip| = {abs(Ip[k]):.0f} A at n_max = {dens[k]:.2e}; max Phi_trap = {1e6 * Phi.max():.2f} uWb; min Bz(0,0) = {Bz0.min():.1f} G")
try:
    c.solve({**c.IDEAS[1], "norm": "phi"})
    phi_msg = "v2's trapped flux (22 uWb) is reachable."
except RuntimeError as ex:
    phi_msg = f"Fixed trapped flux of 22 uWb (v2's normalisation): {ex}."
print(phi_msg)

text = f"""Idea 1: particle sink at the wall, particle source from the RMF ionisation

Model (v3_core.py, options of IDEAS[1])
  - Momentum balance with the ions drifting through the neutrals:  J x B - grad p = M n nu_in u.  With J x B = -e n w_e grad psi
    the particle flux is a drift-diffusion flux  Gamma = -D (grad n + n grad U),  U = e w_e psi / T,  D = mu_i (Te + Ti).
    mu_i = 2.55 m^2/(V s) for Ar+ in Ar at 50 mTorr (reduced mobility 1.53 cm^2/(V s)). GS (v1, v2) is the limit Gamma = 0.
  - Source: ionisation by the electrons that the RMF heats, S = n_n K_iz(Te) n (Lieberman's rate, Te uniform).
  - Sink: the vessel wall, n = 0 there.  div Gamma = S is an eigenproblem: its lowest eigenvalue fixes Te.
  - Kept from v2: one w_e from the torque balance over the whole plasma, B_w = 5 G, sigma_en = 1e-19 m^2, lnL = 10.
  - Normalisation: v2's peak density, {c.BASE['n_O']:.3g} m^-3. Phi_trap, Ip and Rs are outputs.

Results
  - Te = {st['Te']:.2f} eV (v2 assumed 5 eV). At 5 eV, ionisation would outrun the wall loss by ~1000 times: no steady state.
  - Particle confinement time {1e3 * st['tau_p']:.2f} ms. {100 * st['wall_split']:.0f}% of the particles leave through the end walls.
  - w_e/w = {st['we'].max() / st['w_rmf']:.3f} (v2: {v2['we'] / v2['w_rmf']:.3f}): the lower Te lowers nu_en but raises nu_ei.
  - Ip = {st['Ip']:.0f} A (v2: {v2['Ip']:.0f} A). Bz(0,0) = {st['Bz0']:.2f} G: the field is just cancelled at the centre, not reversed.
    The density now vanishes at the wall, which removes the edge current that held v2's separatrix out.
  - The neutrals carry {100 * st['drag_frac']:.0f}% of grad p (volume mean): at 50 mTorr the plasma is not magnetically confined,
    and GS force balance (v1, v2) does not hold.
  - {phi_msg}
    Page 3: the current peaks at |Ip| = {abs(Ip[k]):.0f} A near n_max = {dens[k]:.1e} m^-3, then falls, because nu_ei grows with n and
    w_e ~ 1/nu^2. The largest trapped flux in the scan is {1e6 * Phi.max():.2f} uWb.
  - Power: the ionisation needs P = {st['P_loss'] / 1e3:.1f} kW at this density, but the RMF at 5 G would deliver {st['P_rmf'] / 1e3:.1f} kW.
    The two disagree: B_w should be set by the power balance (idea 2). Both are far above the 0.6 kW available.
"""

out = c.HERE / "v3_idea1_particle_balance.pdf"
with PdfPages(out) as pdf:
    vp.text_page(pdf, "v3 idea 1", text)
    title = (f"v3 idea 1: wall sink + RMF ionisation source. B$_0$ = 17.9 G, Ar 50 mTorr, B$_\\omega$ = 5 G, "
             f"n$_{{max}}$ = {st['n_O']:.3g} m$^{{-3}}$ (v2's), T$_e$ = {st['Te']:.2f} eV from the particle balance")
    vp.page1(pdf, st, v2, title, label="idea 1")
    vp.page2(pdf, st, v2, "v3 idea 1", label="idea 1")
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.5), layout="constrained")
    ax[0, 0].loglog(dens, np.abs(Ip), "o-", color=vp.C_NEW); ax[0, 0].axhline(abs(v2["Ip"]), color=vp.C_V2, ls="--", label="v2")
    ax[0, 0].set(xlabel="n$_{max}$ (m$^{-3}$)", ylabel="|I$_p$| (A)", title="Plasma current against the peak density")
    ax[0, 1].semilogx(dens, Bz0, "o-", color=vp.C_NEW); ax[0, 1].axhline(0, color="0.6")
    ax[0, 1].axhline(v2["Bz0"], color=vp.C_V2, ls="--", label="v2")
    ax[0, 1].set(xlabel="n$_{max}$ (m$^{-3}$)", ylabel="B$_z$(0,0) (G)", title="Field at the centre (< 0: reversed)")
    ax[0, 2].semilogx(dens, 1e6 * Phi, "o-", color=vp.C_NEW); ax[0, 2].axhline(1e6 * v2["Phi"], color=vp.C_V2, ls="--", label="v2: 22 $\\mu$Wb")
    ax[0, 2].set(xlabel="n$_{max}$ (m$^{-3}$)", ylabel="$\\Phi_{trap}$ ($\\mu$Wb)", title="Trapped flux (0: no reversal)")
    ax[1, 0].semilogx(dens, we, "o-", color=vp.C_NEW); ax[1, 0].axhline(v2["we"] / v2["w_rmf"], color=vp.C_V2, ls="--", label="v2")
    ax[1, 0].set(xlabel="n$_{max}$ (m$^{-3}$)", ylabel="$\\omega_e/\\omega$", title="Electron rotation ($\\nu_{ei}$ grows with n)")
    ax[1, 1].semilogx(dens, Te, "o-", color=vp.C_NEW)
    ax[1, 1].set(xlabel="n$_{max}$ (m$^{-3}$)", ylabel="T$_e$ (eV)", title="T$_e$ from the particle balance")
    ax[1, 2].loglog(dens, Pl, "o-", color="#dc2626", label="needed by the ionisation")
    ax[1, 2].loglog(dens, Pr, "s-", color="#2563eb", label="absorbed from the RMF at 5 G")
    ax[1, 2].axhline(600, color="k", ls=":", label="0.6 kW available")
    ax[1, 2].set(xlabel="n$_{max}$ (m$^{-3}$)", ylabel="W", title="Power balance (not imposed in idea 1)")
    for a in ax.flat:
        a.grid(alpha=0.3, which="both"); a.axvline(c.BASE["n_O"], color="0.5", ls=":")
        a.legend(frameon=False, fontsize=8) if a.get_legend_handles_labels()[0] else None
    fig.suptitle("v3 idea 1: scan of the peak density at fixed physics. Dotted vertical line: v2's peak density, used on pages 1-2", fontsize=10)
    pdf.savefig(fig); plt.close(fig)
print("saved", out)
