"""Overview, one page per model: v0, v1 and v2 (the figures of the repository's scripts), then each v3 idea with the idea,
how it is done and the result in one line each, above the idea's main plots.

Run:  python v3/v3_overview.py   ->  v3/v3_overview.pdf   (about 2 minutes; the pages of ideas 8 and 9 are drawn from
      v3_idea8_scan.json and v3_idea9_traces.json, which their scripts write)
"""
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c
import v3_plots as vp
import v3_summary as vs
import v3_idea7_rmf_formation as i7
import v3_idea8_self_consistent as i8
import v3_idea9_formation as i9

PAGES = {
    "v0": ("v0: barebones free-boundary equilibrium", (
        "The simplest free-boundary Grad-Shafranov equilibrium of the RMF-driven FRC in Q-REX.",
        "Uniform 20 G bias, rigid rotor ($\\omega_e = \\omega_{RMF}$, Boltzmann density along $\\psi$), T = 5 eV, n$_O$/n$_{sep}$ = 3, "
        "Green's-function boundary, Picard iteration.",
        "An FRC: I$_p$ = -974 A, separatrix at 10.5 cm, B$_z$(0,0) = -20.3 G, n$_{max}$ = 4.6e18 m$^{-3}$.")),
    "v1": ("v1: the real bias coils, rigid rotor against Solov'ev", (
        "Put in the measured bias coils, and compare the two pressure closures: rigid rotor and Solov'ev.",
        "Coils as 8 x 8 Gauss-Legendre filaments (169 turns, 8.48 A: B$_0$ = 17.9 G), same trapped flux for both profiles.",
        "Rigid rotor I$_p$ = -636 A, R$_s$ = 11.9 cm, B$_z$(0,0) = -14.7 G; Solov'ev -575 A, 10.8 cm, -24.1 G. "
        "The coils set the separatrix shape.")),
    "v2": ("v2: electron rotation from the RMF torque balance", (
        "Set the electron rotation by physics instead of $\\omega_e = \\omega_{RMF}$.",
        "One $\\omega_e$ from RMF torque = e-i + e-n friction (B$_\\omega$ = 5 G input), trapped flux 22 $\\mu$Wb, Ar 50 mTorr; "
        "checked from two starting states.",
        "$\\omega_e/\\omega$ = 0.046, I$_p$ = -1110 A, the FRC fills the vessel (R$_s$ = 15.4 cm). n$_{max}$ = 1.9e19 m$^{-3}$ "
        "would need ~30 kW (Q-REX: 0.6 kW).")),
    1: ("v3 idea 1: particle balance", (
        "Replace the imposed density by a particle balance: a source from RMF ionisation and a sink at the wall.",
        "Continuity with ions dragged by the neutrals, $\\Gamma = -D(\\nabla n + n\\nabla U)$, source n$_n$K$_{iz}$n, n = 0 at "
        "the wall; Te from the eigenvalue.",
        "Te = 1.6 eV, I$_p$ = -506 A, no reversal. With v2's density and 5 G, the RMF would absorb 47 kW for 5.7 kW of losses: "
        "inconsistent.")),
    2: ("v3 idea 2: better source and sink", (
        "Improve the source and the sink, and make the RMF pay for the ionisation.",
        "Argon rates (ionisation, excitation, elastic, Lieberman), Bohm sheath at the wall, B$_\\omega$ set by absorbed power = "
        "ionisation losses.",
        "B$_\\omega$ drops from 5 to 1.50 G (antenna: 1.47 G). I$_p$ = -110 A, no reversal.")),
    3: ("v3 idea 3: $\\omega_e(\\psi)$ from the torque balance on each flux surface", (
        "Let each flux surface rotate at its own rate.",
        "$\\omega_e(\\psi) = \\omega <a>/<a + b>$ on each flux surface (RMF drive a, e-i + e-n friction b), in bins of equal "
        "volume.",
        "e-i friction slows the dense core: $\\omega_e/\\omega$ = 0.004 (core) to 0.05 (edge). The current moves outward, "
        "I$_p$ = -94 A.")),
    4: ("v3 idea 4: $\\omega_e(\\psi)$ from the RMF that actually penetrates", (
        "Drive the electrons with the RMF that penetrates the plasma, not a uniform B$_\\omega$ r.",
        "Linear skin-effect equation for the n = 1 A$_z$ at the slip frequency on the whole domain; torque from the local "
        "|A$_z$|$^2$.",
        "The RMF is screened from the core (skin depth ~2.4 cm): B$_\\omega$ must rise to 6.3 G for the same power. "
        "I$_p$ = -86 A.")),
    5: ("v3 idea 5: closed model, the RMF power sets the density", (
        "Close the model: the absorbed RMF power (600 W, the supply limit) sets the density. No fitted parameter.",
        "n$_{max}$ = P$_{in}$ / (power lost per unit density); inputs are only coil current, pressure, RMF frequency and power.",
        "n$_{max}$ = 1.6e18 m$^{-3}$, Te = 1.6 eV, B$_\\omega$ needed 1.55 G (antenna 1.47 G, b-dot 1.64 G). I$_p$ = -14 A: "
        "far from an FRC.")),
    6: ("v3 idea 6: closed RMF current + Te($\\psi$)", (
        "Fix the two weak points the checks of idea 5 found: the RMF current stops at the end walls, and Te is uniform.",
        "Close the n = 1 current in the vessel ($\\nabla\\cdot J$ = 0, magnetised-electron conductivity, solved with A$_z$); "
        "Te($\\psi$) from an energy balance.",
        "B$_\\omega$ needed 2.29 G (40 % above the b-dot), Te = 1.4-1.8 eV. I$_p$ = -13 A, unchanged: set by the power and "
        "the friction.")),
    7: ("v3 idea 7: the RMF forming (or not) an FRC in time", (
        "Watch the RMF penetrate and drive the current in time, and see whether it reverses the field (videos).",
        "NumericalRMF's Milroy model (Hall term, fixed ions) on idea 5's plasma; at each step the driven current goes into "
        "the real geometry with the coils.",
        "Shot 4931's 1.47 G drives -8 A in about one RMF period: no FRC. 30 G reverses the field (I$_p$ = -627 A), but the "
        "plasma would absorb 23 kW.")),
    8: ("v3 idea 8: the density follows the power the RMF deposits", (
        "Let the density follow the power the RMF deposits (idea 7 froze it at its 600 W value).",
        "For each B$_\\omega$, solve idea 5 with P$_{in}$ = the power absorbed by idea 7's RMF column in that plasma; "
        "scan B$_\\omega$ and the pressure.",
        "Reversal needs 24 G / 38 kW at 5 mTorr, 32 G / 78 kW at 10 mTorr (60x the supply); none up to 50 G at 20-50 "
        "mTorr.")),
    9: ("v3 idea 9: the formation on the plasma time scale", (
        "Follow the formation in real time: the density builds up from a seed as the RMF ionises the gas (videos).",
        "dP/dt = (P$_{abs}$ - P)/$\\tau_p$ on a table of idea 8's states (the RMF settles in microseconds, the density in "
        "milliseconds).",
        "Shot 4931: settles in ~9 ms at I$_p$ = -8 A. 30 G, 5 mTorr: reverses at 0.23 ms, I$_p$ overshoots to -3.7 kA, "
        "then settles at -0.7 kA.")),
}
FIGURES = {"v0": "v0_gs_free_boundary.png", "v1": "v1_gs_free_boundary.png", "v2": "v2_gs_free_boundary_omega_const.png"}


def figure_page(pdf, png, head):
    fig = plt.figure(figsize=(14, 8.5))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.83])
    ax.imshow(plt.imread(png)); ax.axis("off")
    vp.header(fig, *head)
    pdf.savefig(fig); plt.close(fig)


def main():
    out = c.HERE / "v3_overview.pdf"
    v2 = c.load_v2()
    with PdfPages(out) as pdf:
        for v, png in FIGURES.items():
            figure_page(pdf, c.REPO / png, PAGES[v])
        prev = None
        for k in range(1, 7):
            s = c.solve(c.IDEAS[k])
            print(c.summary(s, f"idea {k}"), flush=True)
            vs.page(pdf, k, s, prev, v2, head=PAGES[k])
            prev = s
        i7.summary_page(pdf, i7.run_cases(periods=3, fpp=4), head=PAGES[7])
        i8.summary_page(pdf, *i8.load_scan(), head=PAGES[8])
        i9.summary_page(pdf, head=PAGES[9])
    print("saved", out)


if __name__ == "__main__":
    main()
