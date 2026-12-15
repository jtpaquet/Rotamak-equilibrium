"""One page per v3 idea: vacuum, final state and v2 side by side, midplane cuts, rotation profile, key numbers, and what
the idea changed. Each idea builds on the previous one (v3_core.IDEAS).

Run:  python v3/v3_summary.py   ->  v3/v3_summary.pdf   (about 2 minutes; the pages of ideas 8 and 9 are drawn from the
      results their scripts save, v3_idea8_scan.json and v3_idea9_traces.json)
"""
import textwrap
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c
import v3_plots as vp

B_ANT, B_BDOT = 9.0 * 0.163, 1.64      # RMF amplitude in shot 4931: antenna current x calibration, b-dot (uncalibrated) [G]

NAMES = {1: "Particle sink at the wall, source from RMF ionisation",
         2: "Better source and sink: argon cross-sections, Bohm wall, RMF pays for the ionisation",
         3: "omega_e(psi) from the torque balance on each flux surface",
         4: "omega_e(psi) from the RMF that actually penetrates (skin effect)",
         5: "Closed model: density set by the absorbed power (600 W)",
         6: "RMF current closed inside the vessel (6C) and Te(psi) from the energy balance (6A)"}
NOTES_EXTRA = {}     # later ideas register (new, result) lines here


def notes(k, s, p):
    """What idea k changed, and what came out (s: this idea, p: previous idea)."""
    we = lambda x: f"{x['we'].min() / x['w_rmf']:.2g}" + (f"-{x['we'].max() / x['w_rmf']:.2g}" if np.ptp(x["we"]) > 0 else "")
    common = [f"Ip = {s['Ip']:.0f} A, Bz(0,0) = {s['Bz0']:.1f} G (vacuum 17.9 G), sensor {s['dBz_sensor']:+.1f} G",
              f"Te = {s['Te']:.2f} eV, omega_e/omega = {we(s)}, B_w = {1e4 * s['B_w']:.2f} G"]
    if k == 1:
        new = ["Continuity: RMF ionisation source n_n K_iz n, sink at the wall (n = 0).",
               "Ions dragged by the neutrals: Gamma = -D (grad n + n grad U), D = mu_i (Te + Ti).",
               "Te from ionisation = losses (eigenvalue). Peak density and B_w = 5 G kept from v2."]
        res = [f"Absorbed RMF power {s['P_rmf'] / 1e3:.0f} kW but ionisation losses only {s['P_loss'] / 1e3:.1f} kW: "
               "the power budget is inconsistent.", "With v2's trapped flux (22 uWb) there is no solution."]
    elif k == 2:
        new = ["Lieberman argon rates (ionisation, excitation, elastic), energy cost per ion E_T.",
               "Bohm sheath condition at the wall instead of n = 0.",
               "Power balance: B_w is set so that the RMF pays exactly for the ionisation losses."]
        res = [f"B_w drops from {1e4 * p['B_w']:.1f} G to {1e4 * s['B_w']:.2f} G, close to the antenna's {B_ANT:.2f} G.",
               f"|Ip| {abs(p['Ip']):.0f} -> {abs(s['Ip']):.0f} A. The argon rates alone would reverse the field at 5 G, "
               "but the RMF cannot pay for it."]
    elif k == 3:
        new = ["omega_e(psi) = omega <a>/<a+b> on each flux surface (RMF drive a, friction b),",
               "instead of one value for the whole plasma (v2, ideas 1-2)."]
        res = ["e-i friction in the dense core slows the core electrons, so the current moves to the edge.",
               f"|Ip| {abs(p['Ip']):.0f} -> {abs(s['Ip']):.0f} A."]
    elif k == 4:
        new = ["RMF field from the linear skin-effect equation at the slip frequency",
               "(sigma = n e^2/(m_e nu_e)) instead of a uniform B_w r. Torque from the local |A|^2."]
        res = [f"The RMF is screened from the core (skin depth about 2.4 cm): B_w (vacuum) must rise "
               f"{1e4 * p['B_w']:.2f} -> {1e4 * s['B_w']:.2f} G for the same power.",
               "Without screening the same B_w would reverse the field but absorb 12x the power."]
    elif k == 5:
        new = ["Density no longer imposed: P_in = 600 W (the most Q-REX can deliver) sets it.",
               "Inputs are only coil current, pressure, RMF frequency and absorbed power."]
        res = [f"n_max = {s['n_O']:.2g} m^-3.",
               f"B_w needed {1e4 * s['B_w']:.2f} G, against {B_ANT:.2f} G (antenna) and {B_BDOT:.2f} G (b-dot): "
               "an independent check that passes (but see idea 6).",
               "The plasma current is far too small for an FRC. The 41 G change of hs_y is mostly pickup (the "
               "reversed-bias shot shows the same); the flux loop bounds |Ip| below 50-120 A, consistent."]
    elif k == 6:
        new = ["6C: the n = 1 RMF current closes inside the vessel (div J = 0, J.n = 0 at the walls, magnetised-electron "
               "conductivity along the bias field), solved together with A_z.",
               "6A: Te(psi) from the electron energy balance on each flux surface, heated by the local dissipation.",
               "Metastable stepwise ionisation (6B) was tried and dropped (4-19 %)."]
        res = [f"B_w needed {1e4 * p['B_w']:.2f} -> {1e4 * s['B_w']:.2f} G: the closed current carries less J_z near "
               f"the ends. The check against {B_ANT:.2f} G (antenna) / {B_BDOT:.2f} G (b-dot) now misses by "
               f"{100 * (1e4 * s['B_w'] / B_BDOT - 1):.0f} %.",
               f"Te(psi) {s['Tq'].min():.2f}-{s['Tq'].max():.2f} eV. Ip unchanged ({p['Ip']:.0f} -> {s['Ip']:.0f} A): "
               "set by the power and the friction, not by how the RMF current closes."]
    else:
        new, res = NOTES_EXTRA.get(k, (["(see the idea's own PDF)"], []))
    return new, res + common


def page(pdf, k, s, p, v2, head=None):
    """One page for idea k; with head (v3_overview) the notes are replaced by the current profile."""
    fig, gs = vp.new_page(2, 4, height_ratios=[1.5, 1], width_ratios=[1, 1, 1, 1.3])
    vp.flux_maps(fig, gs, [
        ("Vacuum (coils only)", s["psi_vac"], None),
        (f"Idea {k}: I$_p$ = {s['Ip']:.0f} A, n$_{{max}}$ = {s['n_O']:.2g} m$^{{-3}}$", s["psi"], s["n"]),
        (f"v2: I$_p$ = {v2['Ip']:.0f} A, n$_{{max}}$ = {v2['n_O']:.2g} m$^{{-3}}$", v2["psi"], v2["n"])], 0.7)
    lines = vp.compared(s, v2, p, f"idea {k}", f"idea {k - 1}")
    ax = fig.add_subplot(gs[0, 3])
    if head:
        vp.midplane(ax, lines, "Jt", xlim=(0, 17)); ax.axhline(0, color="0.75", lw=0.7)
    else:
        new, res = notes(k, s, p)
        ax.axis("off")
        wrap = lambda ls: "\n".join(textwrap.fill(l, 60, initial_indent="- ", subsequent_indent="  ") for l in ls)
        txt = "What changed\n" + wrap([" ".join(new)]) + "\n\nResult\n" + wrap(res)
        ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, transform=ax.transAxes, linespacing=1.35)

    ax = fig.add_subplot(gs[1, 0])
    vp.midplane(ax, [(vp.vacuum(s), "vacuum", dict(ls="--", color=vp.C_VAC))] + lines, "Bz")
    ax.axhline(0, color="0.75", lw=0.7); ax.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
    ax.legend(frameon=False, fontsize=7.5)
    ax = fig.add_subplot(gs[1, 1])
    top = max(x["n"].max() for x, _, _ in lines)
    vp.midplane(ax, lines, "n", ylim=(top * 3e-4, top * 2))
    vp.rotation_profile(fig.add_subplot(gs[1, 2]), lines, title="Electron rotation")
    keep = ("Te", "n_max", "B_w", "w_e", "Ip", "Phi", "Bz(0,0)", "dBz", "P absorbed", "share of grad p")
    vp.state_table(fig.add_subplot(gs[1, 3]), lines[::-1], keep, lw=0.4)
    vp.finish(pdf, fig, f"v3 idea {k}: {NAMES.get(k, '')}. B$_0$ = 17.9 G, Ar {s['P']['p_mTorr']:.0f} mTorr", head, fontsize=11)


def main(ideas=None):
    v2 = c.load_v2()
    out = c.HERE / "v3_summary.pdf"
    prev = None
    with PdfPages(out) as pdf:
        for k in ideas or sorted(k for k in c.IDEAS if isinstance(k, int)):
            s = c.solve(c.IDEAS[k])
            print(c.summary(s, f"idea {k}"), flush=True)
            page(pdf, k, s, prev, v2)
            prev = s
        if ideas is None:                      # idea 7 is time-dependent: its own page (two short runs, about 30 s)
            import v3_idea7_rmf_formation as i7
            i7.summary_page(pdf, i7.run_cases(periods=3, fpp=4))
            import v3_idea8_self_consistent as i8   # idea 8: from the scan saved by its script (the scan takes ~20 min)
            if i8.SCAN.exists():
                i8.summary_page(pdf, *i8.load_scan())
            import v3_idea9_formation as i9         # idea 9: from the time traces saved by its script
            if i9.TRACES.exists():
                i9.summary_page(pdf)
    print("saved", out)


if __name__ == "__main__":
    main()
