"""v3 idea 6: the two improvements that survived the checks of idea 5, together.

6A, electron energy balance on each flux surface: Te(psi) from RMF heating = ionisation, excitation, elastic and wall
    losses + conduction (Bohm-limited chi_perp) + convection with the particle flux (v3_idea6A_energy_check.py).
6C, the n = 1 RMF current closes inside the vessel: idea 5 drives J_z = sigma E_z and lets it stop at the end walls.
    The n = 1 potential phi makes div J = 0 with J.n = 0 at the walls, with the magnetised electron conductivity tensor
    in the bias field (parallel, perpendicular, Hall), solved with A_z (v3_idea6C_closure_check.py: analytic checks).
    The heating of 6A is then the local Joule dissipation of the closed current + the friction work of the rotation.
6B (metastable stepwise ionisation) was tried and dropped: 4-19 % of the ionisation, Te almost unchanged.

Run:  python v3/v3_idea6_closed_energy.py   ->  v3/v3_idea6_closed_energy.pdf   (about 5 minutes)
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import v3_core as c
import v3_plots as vp

v2, prev, st = vp.solve_idea(6)
s6A, s6C = c.solve(c.IDEAS["6A"]), c.solve(c.IDEAS["6C"])
for s, name in ((s6A, "idea 6A"), (s6C, "idea 6C")):
    print(c.summary(s, name))
B_ANT, B_DOT = 9.0 * 0.163, 1.64                 # RMF of shot 4931 from the antenna current, and from the b-dot probe [G]

# other operating points: 6 kW at 50 mTorr, 600 W at 5 mTorr (idea 5 against idea 6)
points = {}
for lab, o in (("6 kW, 50 mTorr", dict(P_in=6000.0)), ("600 W, 5 mTorr", dict(p_mTorr=5))):
    for k in (5, 6):
        try:
            points[lab, k] = c.solve({**c.IDEAS[k], **o})
            print(c.summary(points[lab, k], f"idea {k}, {lab}"))
        except Exception as ex:
            print(f"idea {k}, {lab} failed: {ex}")


def heating(s):
    """Local heating of the electrons by the RMF [W/m^3] (v3_core.rmf_drive)."""
    n_v = s["n"][:c.nr_v, :c.nz_v]
    return c.rmf_drive(s["P"], s.get("Te_x", s["Te"]), n_v, s["we"], s["B_w"], s["n_n"], s["w_rmf"], s["psi"])[-1]


def end_share(s):
    """Share of the RMF heating in |z| > 15 cm (near the end walls, at 23.8 cm)."""
    p = heating(s) * c.Vcv
    return p[:, c.z[:c.nz_v] > 0.15].sum() / p.sum()


Tq = st["Tq"]
text = f"""Idea 6: closed RMF current (6C) and electron energy balance Te(psi) (6A), on top of idea 5

What the review of idea 5 found (swarm of checks, details in the README)
  - Numerics: grid h/2 changes < 0.6 %, skin effect within 1 % of the analytic solution, power identities 2e-4: fine.
  - Physics: the RMF current J_z had nowhere to go at the end walls (div J != 0). Closing it is the largest correction.
    Te is uniform although the RMF heats the edge. Stepwise ionisation through the metastables (6B): 4-19 %, dropped.

Model
  - 6C: E = i w_s A_z z - grad phi, J = sigma_hat . E (sigma_par = sigma, sigma_perp = sigma/(1 + x^2), Hall x sigma_perp, x = w_ce/nu_e,
    along b from psi); div J = 0, J.n = 0 at the walls (Q1 finite elements), solved together with A_z. The field of the closing
    J_r, J_theta is left out (EMF ratio 0.5 to the electrostatic field; torque change ~ 0). omega_e under-relaxed (0.3).
  - 6A: Te on each flux surface from the energy balance; heating = local Joule dissipation of the closed current + friction work.

Results at 600 W, 50 mTorr, B0 = 17.9 G (idea 5 -> 6A, 6C -> 6)
  - RMF amplitude needed: {1e4 * prev['B_w']:.2f} -> {1e4 * s6A['B_w']:.2f}, {1e4 * s6C['B_w']:.2f} -> {1e4 * st['B_w']:.2f} G. The closed current carries less J_z near the ends, so the
    same power needs a stronger RMF. Shot 4931: {B_ANT:.2f} G (antenna current) and {B_DOT:.2f} G (b-dot): idea 5's agreement was partly luck;
    idea 6 is {1e4 * st['B_w'] / B_DOT:.1f} times the b-dot value. Left out: the end-turn field of the closing currents, the antenna's end turns.
  - Te(psi) {Tq[0]:.2f} eV (core) to {Tq[-1]:.2f} eV (edge), max {Tq.max():.2f} eV, mean {st['Te']:.2f} eV (idea 5: uniform {prev['Te']:.2f} eV).
    {100 * end_share(st):.0f} % of the heating is near the end walls (|z| > 15 cm; idea 5: {100 * end_share(prev):.0f} %).
  - n_max {prev['n_O']:.2e} -> {st['n_O']:.2e} m^-3, omega_e/omega {prev['we'].min() / prev['w_rmf']:.3f}-{prev['we'].max() / prev['w_rmf']:.3f} -> {st['we'].min() / st['w_rmf']:.4f}-{st['we'].max() / st['w_rmf']:.3f}.
  - Ip {prev['Ip']:.0f} -> {st['Ip']:.0f} A, Bz(0,0) {prev['Bz0']:.1f} -> {st['Bz0']:.1f} G, field change at the Hall sensor {prev['dBz_sensor']:+.1f} -> {st['dBz_sensor']:+.1f} G.
    The plasma current is set by the power and the friction (momentum balance), not by how the RMF current closes.
""" + "".join(f"""  - {lab}: idea 5 B_w {1e4 * points[lab, 5]['B_w']:.2f} G, Ip {points[lab, 5]['Ip']:.0f} A -> idea 6 B_w {1e4 * points[lab, 6]['B_w']:.2f} G, Ip {points[lab, 6]['Ip']:.0f} A, Bz(0,0) {points[lab, 6]['Bz0']:.1f} G.
""" for lab in ("6 kW, 50 mTorr", "600 W, 5 mTorr") if (lab, 5) in points and (lab, 6) in points) + """    At 5 mTorr the closure is not robust (cycles unless under-relaxed; B_w 2.9-4.0 G with b tilted or along z): qualitative only.

Verdict: the conclusions of idea 5 hold (Ip ~ -14 A, no FRC at 600 W). The RMF amplitude check now misses by ~40 %.
"""
title = (f"v3 idea 6: closed RMF current + Te($\\psi$). B$_0$ = 17.9 G, Ar 50 mTorr, 600 W, n$_{{max}}$ = {st['n_O']:.3g} m$^{{-3}}$, "
         f"T$_e$ = {Tq.min():.2f}-{Tq.max():.2f} eV, B$_\\omega$ (vacuum) = {1e4 * st['B_w']:.2f} G")

with vp.idea_pdf(__file__, 6, text, title, st, v2, prev) as pdf:
    fig, gs = vp.new_page(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    vp.field_map(ax, st["Te_x"], "plasma", Tq.min() - 0.1, Tq.max() + 0.05, "T$_e$ (eV), idea 6 (energy balance on each flux surface)",
                 psi=st["psi"], color="w")
    ax.set_ylabel("z (cm)")
    H5, H6 = heating(prev), heating(st)
    top = np.log10(max(H5.max(), H6.max()))
    for j, (H, lab) in enumerate(((H5, "idea 5 (open current)"), (H6, "idea 6 (closed current)"))):
        vp.field_map(fig.add_subplot(gs[0, 1 + j]), np.log10(np.maximum(H, 10 ** (top - 3))), "inferno", top - 3, top,
                     f"RMF heating of the electrons, log$_{{10}}$ (W/m$^3$)\n{lab}, {100 * end_share({0: prev, 1: st}[j]):.0f} % at |z| > 15 cm")
    lines = [(prev, "idea 5", dict(color=vp.C_PREV, ls="-.")), (s6A, "6A: Te($\\psi$)", dict(color="#7c3aed", ls=":")),
             (s6C, "6C: closed current", dict(color="#0891b2", ls="--")), (st, "idea 6 = 6A + 6C", dict(color=vp.C_NEW, lw=1.6))]
    ax = fig.add_subplot(gs[1, 0])
    vp.rotation_profile(ax, lines); ax.legend(frameon=False, fontsize=7.5)
    ax = fig.add_subplot(gs[1, 1])
    vp.midplane(ax, lines, "n"); ax.legend(frameon=False, fontsize=7.5)
    ax = fig.add_subplot(gs[1, 2])
    vp.state_table(ax, [(s, short, sty) for (s, _, sty), short in zip(lines, ("5", "6A", "6C", "6"))], keep=("Te", "n_max", "B_w", "w_e", "Ip", "Bz(0,0)", "dBz", "tau_p", "share"), lw=0.4)
    ax.set_title(f"Ideas 5, 6A, 6C, 6. Shot 4931: B$_\\omega$ = {B_ANT:.2f} G (antenna), {B_DOT:.2f} G (b-dot)", fontsize=9)
    vp.save_page(pdf, fig, "v3 idea 6: what the closed current and the energy balance change (600 W, 50 mTorr)")

    png = Path(c.HERE) / "v3_idea6C_closure_check.png"
    if png.exists():
        fig = plt.figure(figsize=(14, 8.5))
        ax = fig.add_axes([0, 0, 1, 0.97]); ax.imshow(plt.imread(png)); ax.axis("off")
        vp.save_page(pdf, fig, "v3 idea 6: check of the closure (v3_idea6C_closure_check.py: analytic finite cylinder, div J, power)")
