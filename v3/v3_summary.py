"""One page per v3 idea: vacuum, final state and v2 side by side, midplane cuts, rotation profile, key numbers, and what
the idea changed. Each idea builds on the previous one (v3_core.IDEAS).

Run:  python v3/v3_summary.py   ->  v3/v3_summary.pdf   (about 30 s)
"""
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c
import v3_plots as vp

B_ANT, B_BDOT = 9.0 * 0.163, 1.64      # RMF amplitude in shot 4931: antenna current x calibration, b-dot (uncalibrated) [G]

NAMES = {1: "Particle sink at the wall, source from RMF ionisation",
         2: "Better source and sink: argon cross-sections, Bohm wall, RMF pays for the ionisation",
         3: "omega_e(psi) from the torque balance on each flux surface",
         4: "omega_e(psi) from the RMF that actually penetrates (skin effect)",
         5: "Closed model: density set by the absorbed power (600 W)"}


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
               "an independent check that passes.",
               "The plasma current is far too small for an FRC. The measured 41 G change at the sensor is about 100x "
               "what the model gives."]
    else:
        new, res = NOTES_EXTRA.get(k, (["(see the idea's own PDF)"], []))
    return new, res + common


NOTES_EXTRA = {}     # later ideas register (new, result) lines here


def page(pdf, k, s, p, v2):
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 1], width_ratios=[1, 1, 1, 1.3])
    for j, (t, ps, n) in enumerate((("Vacuum (coils only)", s["psi_vac"], None),
                                    (f"Idea {k}: I$_p$ = {s['Ip']:.0f} A, n$_{{max}}$ = {s['n_O']:.2g} m$^{{-3}}$", s["psi"], s["n"]),
                                    (f"v2: I$_p$ = {v2['Ip']:.0f} A, n$_{{max}}$ = {v2['n_O']:.2g} m$^{{-3}}$", v2["psi"], v2["n"]))):
        ax = fig.add_subplot(gs[0, j])
        pc_ = vp.flux_map(ax, ps, n, t)
        pc = pc_ if pc_ is not None else locals().get("pc")
        if j == 0:
            ax.set_ylabel("z (cm)")
    fig.colorbar(pc, ax=fig.axes[1:3], label="n / n$_{max}$ (each panel)", shrink=0.7)
    new, res = notes(k, s, p)
    ax = fig.add_subplot(gs[0, 3]); ax.axis("off")
    wrap = lambda ls: "\n".join(textwrap.fill(l, 60, initial_indent="- ", subsequent_indent="  ") for l in ls)
    txt = "What changed\n" + wrap([" ".join(new)]) + "\n\nResult\n" + wrap(res)
    ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, transform=ax.transAxes, linespacing=1.35)

    lines = [(None, "vacuum", dict(ls="--", color=vp.C_VAC)), (v2, "v2", dict(color=vp.C_V2))]
    if p is not None:
        lines.append((p, f"idea {k - 1}", dict(ls="-.", color=vp.C_PREV)))
    lines.append((s, f"idea {k}", dict(color=vp.C_NEW, lw=1.6)))
    ax = fig.add_subplot(gs[1, 0])
    for x, lab, sty in lines:
        if x is None:
            ps = s["psi_vac"]; Bz = np.gradient(ps, c.h, axis=0)[:, 0] / np.where(c.r > 0, c.r, 1); Bz[0] = 2 * ps[1, 0] / c.h**2
        else:
            Bz = x["Bz"][:, 0]
        ax.plot(100 * c.r, 1e4 * Bz, label=lab, **sty)
    ax.axhline(0, color="0.75", lw=0.7); ax.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
    ax.set(xlabel="r (cm), midplane", ylabel="B$_z$ (G)", title="Axial field, midplane"); ax.legend(frameon=False, fontsize=7.5)
    ax = fig.add_subplot(gs[1, 1])
    for x, lab, sty in lines[1:]:
        ax.semilogy(100 * c.rv, x["n"][:c.nr_v, 0], label=lab, **sty)
    top = max(x["n"].max() for x, _, _ in lines[1:])
    ax.set(xlabel="r (cm), midplane", ylabel="n (m$^{-3}$)", title="Density, midplane", ylim=(top * 3e-4, top * 2))
    ax = fig.add_subplot(gs[1, 2])
    for x, lab, sty in lines[1:]:
        if np.ndim(x["we"]) == 0:
            ax.axhline(x["we"] / x["w_rmf"], label=lab, **sty)
        else:
            ax.plot(100 * c.r_vol(x["psi"][:c.nr_v, :c.nz_v], x["pc"]), x["wc"] / x["w_rmf"], label=lab, **sty)
    ax.set(xlabel="volume-equivalent radius of the flux surface (cm)", ylabel="$\\omega_e/\\omega_{RMF}$", yscale="log",
           title="Electron rotation"); ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs[1, 3])
    states, cols = [s], ["", f"idea {k}"]
    if p is not None:
        states.append(p); cols.append(f"idea {k - 1}")
    states.append(v2); cols.append("v2")
    keep = ("Te", "n_max", "B_w", "w_e", "Ip", "Phi", "Bz(0,0)", "dBz", "P absorbed", "share of grad p")
    vp.table(ax, [r for r in vp.fmt_rows(states) if r[0].startswith(keep)], cols, lw=0.4)
    fig.suptitle(f"v3 idea {k}: {NAMES.get(k, '')}. B$_0$ = 17.9 G, Ar {s['P']['p_mTorr']:.0f} mTorr", fontsize=11)
    pdf.savefig(fig); plt.close(fig)


def main(ideas=None):
    v2 = c.load_v2()
    ideas = ideas or sorted(c.IDEAS)
    out = c.HERE / "v3_summary.pdf"
    prev = None
    with PdfPages(out) as pdf:
        for k in ideas:
            s = c.solve(c.IDEAS[k])
            print(c.summary(s, f"idea {k}"), flush=True)
            page(pdf, k, s, prev, v2)
            prev = s
    print("saved", out)


if __name__ == "__main__":
    main()
