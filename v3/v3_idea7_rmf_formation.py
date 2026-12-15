"""v3 idea 7: how the RMF builds (or fails to build) an FRC in time.

NumericalRMF's time-dependent penetration model (Milroy 1999, fixed ions, Hall term), ported to v3_rmf_time.py, is run on
the plasma that idea 5 computes for Q-REX (density profile and Te at 600 W, 50 mTorr; resistivity from e-n and e-i
collisions). Each time step's driven current is put into the real geometry with the bias coils (Ampere's law, as in the GS
solver), which shows the field of the driven current forming in (r, z). Two cases: the RMF of shot 4931 (antenna 1.47 G),
and an RMF strong enough to reverse the field. A scan gives the RMF needed for reversal at each pressure.

Run:  python v3/v3_idea7_rmf_formation.py   ->  v3/v3_idea7_rmf_formation.pdf, v3/v3_idea7_*.mp4   (about 15 minutes)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.ticker import NullFormatter
import sys
import v3_core as c
import v3_plots as vp
import v3_rmf_time as rt

B_ANT = 9.0 * 0.163                         # RMF of shot 4931: antenna current x calibration [G]
CASES = {"qrex": dict(p=50, Bw=B_ANT, label=f"Q-REX: B$_\\omega$ = {B_ANT:.2f} G (antenna, shot 4931)"),
         "frc": dict(p=50, Bw=30.0, label="B$_\\omega$ = 30 G (20x the antenna)")}
PERIODS, FPP = 3, 60                        # RMF periods simulated, frames per period (video at 20 fps: 3 s per RMF period)


def gamma_lambda(col):
    """Milroy's parameters on the axis: gamma = omega_ce(B_w)/nu_e, lambda = R/delta."""
    nu = col.eta[0] * col.n[0] * c.e**2 / c.me
    return c.e * col.B_w / (c.me * nu), col.R * np.sqrt(c.mu0 * col.w / (2 * col.eta[0]))


def gamma_c(lam):
    """Milroy 1999 Eqs. (14)-(15) (as in NumericalRMF)."""
    return 1.12 * lam if lam <= 6.5 else 1.12 * lam * (1 + 0.12 * (lam - 6.5) ** 0.4)


def run_case(st, Bw_G, periods=PERIODS, fpp=FPP):
    col = rt.column_from_state(st, Bw_G * 1e-4)
    t, A, B = col.run(periods, frames_per_period=fpp)
    frames = [rt.to_2d(st, col, b) for b in B]
    return dict(st=st, col=col, t=t, A=A, B=B, frames=frames, Bw=Bw_G,
                Ip=np.array([f["Ip"] for f in frames]), Bz0=np.array([f["Bz0"] for f in frames]),
                P_abs=np.array([f["P_abs"] for f in frames]), alpha=col.alpha(B))


def lab_time(case, k):
    tp = case["t"][k]
    return f"t = {1e6 * tp * 2 * np.pi / case['col'].w:5.1f} $\\mu$s ({tp:4.2f} RMF periods)"


def map_2d(ax, case, k, Jmax, title=True):
    f = case["frames"][k]
    pc = ax.pcolormesh(vp.X, vp.Zf, vp.full(1e-3 * f["Jt"]).T, cmap="RdBu_r", vmin=-1e-3 * Jmax, vmax=1e-3 * Jmax,
                       shading="gouraud", rasterized=True)
    psi = f["psi"]
    lev = vp.OPEN_LEVELS
    if psi[c.cell].min() < 0:
        lev = np.r_[np.linspace(psi[c.cell].min(), 0, 6)[1:-1], lev]
    ax.contour(vp.X, vp.Zf, vp.full(psi).T, levels=np.sort(lev), colors="0.25", linewidths=0.5)
    if psi[c.cell].min() < 0:
        ps = psi.copy(); ps[0] = ps[1]
        ax.contour(vp.X, vp.Zf, vp.full(ps).T, levels=[0], colors="#dc2626", linewidths=1.6)
    vp.frame(ax)
    ax.set(xlabel="r (cm)", ylabel="z (cm)")
    if title:
        ax.set_title(f"{lab_time(case, k)}\nI$_p$ = {f['Ip']:.0f} A, B$_z$(0,0) = {f['Bz0']:.1f} G", fontsize=9)
    return pc


def rmf_panel(ax, case, k):
    col = case["col"]
    x, y, F = rt.rmf_lines(col, case["A"][k], 2 * np.pi * case["t"][k])
    nn = np.interp(np.hypot(x, y), col.r, col.n / col.n.max(), right=0)
    ax.pcolormesh(100 * col.R * x, 100 * col.R * y, nn, cmap="Blues", vmin=0, vmax=1.3, shading="gouraud", rasterized=True)
    lev = np.linspace(-0.8, 0.8, 17) * col.B_w
    ax.contour(100 * col.R * x, 100 * col.R * y, F, levels=lev, colors="k", linewidths=0.6)
    ax.add_patch(Circle((0, 0), 100 * col.R, fill=False, ec="k", lw=1.2))
    ax.set_aspect("equal"); ax.set(xlabel="x (cm)", ylabel="y (cm)")
    ax.set_title("RMF field lines, midplane, frame rotating with the RMF\n(blue: plasma density)", fontsize=9)


def draw_frame(fig, case, k, Jmax, title):
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    pc = map_2d(ax, case, k, Jmax, title=False)
    ax.set_title("Driven current J$_\\theta$ (colour) and flux surfaces\nred: separatrix (reversed field)", fontsize=9)
    fig.colorbar(pc, ax=ax, shrink=0.6, label="J$_\\theta$ (kA/m$^2$)")
    rmf_panel(fig.add_subplot(gs[0, 1]), case, k)
    ax = fig.add_subplot(gs[0, 2])
    f, vac = case["frames"][k], c.bz(case["st"]["psi_vac"])[:, 0]
    ax.plot(100 * c.r, 1e4 * vac, "--", color=vp.C_VAC, label="vacuum (bias coils)")
    ax.plot(100 * c.r, 1e4 * f["Bz"][:, 0], color=vp.C_NEW, lw=1.6, label="with the driven current")
    ax.axhline(0, color="0.6", lw=0.7); ax.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
    lo = min(-5, 1e4 * min(fr["Bz"][:, 0].min() for fr in case["frames"]) - 2)
    ax.set(xlabel="r (cm), midplane", ylabel="B$_z$ (G)", title="Axial field at the midplane", ylim=(lo, 20))
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[1, 1])
    col = case["col"]
    Br, _ = col.B_perp(case["A"][k])
    ax.plot(100 * col.R * col.r, Br, color="#0891b2", label="|B$_r$|/B$_\\omega$ (RMF reaching r)")
    ax.plot(100 * col.R * col.r, rt.omega_ratio(col, case["B"][k]), color="#16a34a", label="$\\omega_e/\\omega$ (electron rotation)")
    ax.set(xlabel="r (cm), midplane", ylim=(0, 1.1), title="RMF penetration and electron rotation")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, 2])
    tus = 1e6 * case["t"] * 2 * np.pi / col.w
    ax.plot(tus, case["Bz0"], color="0.75"); ax.plot(tus[:k + 1], case["Bz0"][:k + 1], color="#7c3aed", lw=1.6)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set(xlabel="t ($\\mu$s)", ylabel="B$_z$(0,0) (G)", title="Field at the centre and plasma current")
    ax.yaxis.label.set_color("#7c3aed")
    ax2 = ax.twinx()
    ax2.plot(tus, -case["Ip"], color="0.85"); ax2.plot(tus[:k + 1], -case["Ip"][:k + 1], color="#dc2626", lw=1.6)
    ax2.set_ylabel("|I$_p$| (A)", color="#dc2626")
    fig.suptitle(f"{title}   {lab_time(case, k)}", fontsize=11)


def video(case, path, title, fps=20):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, layout="constrained")
    Jmax = max(np.abs(f["Jt"]).max() for f in case["frames"]) or 1.0
    writer = FFMpegWriter(fps=fps, bitrate=3000)
    with writer.saving(fig, str(path), dpi=100):
        for k in range(len(case["t"])):
            fig.clf()
            draw_frame(fig, case, k, Jmax, title)
            writer.grab_frame()
    plt.close(fig)


def snapshots(pdf, case, title, ks):
    fig, gs = vp.new_page(2, len(ks), height_ratios=[2.2, 1])
    Jmax = max(np.abs(f["Jt"]).max() for f in case["frames"]) or 1.0
    for j, k in enumerate(ks):
        ax = fig.add_subplot(gs[0, j]); pc = map_2d(ax, case, k, Jmax)
        if j:
            ax.set_ylabel("")
    fig.colorbar(pc, ax=fig.axes[:len(ks)], shrink=0.6, label="J$_\\theta$ (kA/m$^2$)")
    col = case["col"]; tus = 1e6 * case["t"] * 2 * np.pi / col.w
    ax = fig.add_subplot(gs[1, :2]); ax.plot(tus, case["Bz0"], color="#7c3aed"); ax.axhline(0, color="0.6", lw=0.7)
    ax.set(xlabel="t ($\\mu$s)", ylabel="G", title="B$_z$ at the centre")
    ax = fig.add_subplot(gs[1, 2:4]); ax.plot(tus, -case["Ip"], color="#dc2626")
    ax.set(xlabel="t ($\\mu$s)", ylabel="A", title="|I$_p$|")
    ax = fig.add_subplot(gs[1, 4:]); ax.plot(tus, 1e-3 * case["P_abs"], color="#0891b2")
    ax.set(xlabel="t ($\\mu$s)", ylabel="kW", title="RMF power (omega x friction torque)")
    vp.save_page(pdf, fig, title)


def threshold_scan(pressures=(5, 10, 20, 50), Bws=(B_ANT, 3, 5, 10, 15, 20, 30), periods=12):
    """Steady state after `periods` RMF periods for each pressure (idea-5 plasma at 600 W) and RMF amplitude."""
    out = {}
    for p in pressures:
        st = c.solve({**c.IDEAS[5], "p_mTorr": p})
        for Bw in Bws:
            col = rt.column_from_state(st, Bw * 1e-4)
            t, A, B = col.run(periods, frames_per_period=1)
            f = rt.to_2d(st, col, B[-1])
            g, lam = gamma_lambda(col)
            out[p, Bw] = dict(Bz0=f["Bz0"], Ip=f["Ip"], P=f["P_abs"], gam=g, lam=lam, gc=gamma_c(lam), n=st["n_O"], Te=st["Te"],
                              settled=abs(col.alpha(B[-1]) - col.alpha(B[-3])) < 0.01 * max(col.alpha(B[-1]), 1e-12))
            print(f"p {p} mTorr Bw {Bw:5.2f} G: gamma {g:.2f} lambda {lam:.2f} gamma_c {gamma_c(lam):.2f} Ip {f['Ip']:.0f} A "
                  f"Bz0 {f['Bz0']:.1f} G P {f['P_abs'] / 1e3:.1f} kW", flush=True)
    return out, pressures, Bws


def scan_page(pdf, scan, pressures, Bws):
    fig, gs = vp.new_page(1, 3)
    cols = dict(zip(pressures, ("#7c3aed", "#0891b2", "#16a34a", "#1f4e79")))
    for j, (key, lab, f) in enumerate((("Bz0", "B$_z$(0,0) (G), steady", 1), ("Ip", "|I$_p$| (A)", -1), ("P", "RMF power (kW)", 1e-3))):
        ax = fig.add_subplot(gs[0, j])
        for p in pressures:
            y = np.array([f * scan[p, b][key] for b in Bws])
            ax.plot(Bws, y, "o-", ms=3, color=cols[p], label=f"{p} mTorr (n$_{{max}}$ = {scan[p, Bws[0]]['n']:.1e})")
            if key == "Bz0":
                bc = [b for b in Bws if scan[p, b]["gam"] > scan[p, b]["gc"]]
                if bc:
                    ax.axvline(min(bc), color=cols[p], ls=":", lw=0.8)
        ax.axvline(B_ANT, color="#c2410c", lw=1.0, label="antenna, shot 4931")
        ax.set(xscale="log", xlabel="B$_\\omega$, vacuum (G)", title=lab); ax.grid(alpha=0.3, which="both")
        ax.set_xticks(Bws, [f"{b:.3g}" for b in Bws]); ax.xaxis.set_minor_formatter(NullFormatter())
        if key == "Bz0":
            ax.axhline(0, color="0.5", lw=0.7)
        else:
            ax.set_yscale("log")
        if j == 0:
            ax.legend(frameon=False, fontsize=7.5)
    vp.save_page(pdf, fig, "v3 idea 7: RMF needed for reversal, plasma of idea 5 at 600 W for each pressure "
                           "(dotted: Milroy's gamma = gamma_c on the axis)")


def validation_page(pdf):
    try:
        tr, ar, t, a = rt.test_against_numericalrmf(periods=30)
    except ImportError:
        return None
    fig, gs = vp.new_page(1, 2)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(tr, ar, color="k", lw=2.5, alpha=0.4, label="NumericalRMF (rmf_solver.py)")
    ax.plot(t, a, color="#1f4e79", ls="--", label="v3_rmf_time (physical units, profiles)")
    ax.set(xlabel="RMF periods", ylabel="$\\alpha$", title="Milroy's case: $\\lambda$ = 11.07, $\\gamma$ = 16.6, uniform plasma")
    ax.legend(frameon=False)
    ax = fig.add_subplot(gs[0, 1])
    m = min(len(ar), len(a))
    ax.semilogy(t[:m], np.abs(a[:m] / ar[:m] - 1), color="#1f4e79")
    ax.set(xlabel="RMF periods", title="relative difference")
    vp.save_page(pdf, fig, "v3 idea 7: check of the port against NumericalRMF")
    return np.max(np.abs(a[:m] / ar[:m] - 1)[5:])


def summary_page(pdf, cases, head=None):
    """One page for v3_summary: final state of both cases, the Q-REX vacuum, and the time traces. With head (v3_overview)
    the notes are replaced by the RMF field lines of the reversed case."""
    fig, gs = vp.new_page(2, 4, height_ratios=[1.6, 1], width_ratios=[1, 1, 1, 1.3])
    st = cases["qrex"]["st"]
    ax = fig.add_subplot(gs[0, 0]); vp.flux_map(ax, st["psi_vac"], None, "Vacuum (coils only)"); ax.set_ylabel("z (cm)")
    for j, key in enumerate(("qrex", "frc")):
        cs = cases[key]
        ax = fig.add_subplot(gs[0, 1 + j])
        Jmax = max(np.abs(f["Jt"]).max() for f in cs["frames"]) or 1.0
        map_2d(ax, cs, len(cs["t"]) - 1, Jmax, title=False)
        ax.set_title(f"{cs['label']}\nI$_p$ = {cs['Ip'][-1]:.0f} A, B$_z$(0,0) = {cs['Bz0'][-1]:.1f} G", fontsize=9); ax.set_ylabel("")
    ax = fig.add_subplot(gs[0, 3])
    q, f = cases["qrex"], cases["frc"]
    gq, lq = gamma_lambda(q["col"]); gf, _ = gamma_lambda(f["col"])
    if head:
        rmf_panel(ax, f, -1); ax.set_title(f"RMF field lines, {f['Bw']:.0f} G, end (blue: density)", fontsize=9)
    txt = (f"What changed\n- NumericalRMF's time-dependent RMF penetration (Milroy 1999,\n  Hall term, fixed ions) ported into v3 "
           f"with eta(r) and n(r)\n  from idea 5. The driven current is put in the real\n  geometry with the bias coils at each step.\n\n"
           f"Result\n- Shot 4931's RMF ({B_ANT:.2f} G): gamma = {gq:.2f}, lambda = {lq:.1f},\n  gamma_c = {gamma_c(lq):.1f}. "
           f"Half the RMF reaches the axis but\n  the electrons are too collisional to follow it:\n  omega_e/omega = 1-3 %, "
           f"I_p = {q['Ip'][-1]:.0f} A. No FRC.\n"
           f"- {f['Bw']:.0f} G (gamma = {gf:.1f}): the RMF penetrates in about\n  one period, the electrons co-rotate, "
           f"I_p = {f['Ip'][-1]:.0f} A,\n  B_z(0,0) = {f['Bz0'][-1]:.1f} G: an FRC. It needs about\n"
           f"  {f['P_abs'][-1] / 1e3:.0f} kW at this density (Q-REX: 0.6 kW).\n- Videos: v3_idea7_qrex.mp4, v3_idea7_frc.mp4")
    if not head:
        ax.axis("off"); ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, transform=ax.transAxes, linespacing=1.35)
    for j, (key, lab, fac) in enumerate((("Bz0", "B$_z$(0,0) (G)", 1), ("Ip", "|I$_p$| (A)", -1), ("P_abs", "RMF power (kW)", 1e-3))):
        ax = fig.add_subplot(gs[1, j])
        for kk, sty in (("qrex", dict(color=vp.C_V2)), ("frc", dict(color=vp.C_NEW))):
            cs = cases[kk]
            ax.plot(1e6 * cs["t"] * 2 * np.pi / cs["col"].w, fac * cs[key], label=f"B$_\\omega$ = {cs['Bw']:.2f} G", **sty)
        ax.set(xlabel="t ($\\mu$s)", title=lab, yscale="linear" if key == "Bz0" else "log")
        if key == "Bz0":
            ax.axhline(0, color="0.6", lw=0.7); ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[1, 3])
    for kk, sty in (("qrex", dict(color=vp.C_V2)), ("frc", dict(color=vp.C_NEW))):
        cs = cases[kk]; col = cs["col"]
        ax.plot(100 * col.R * col.r, rt.omega_ratio(col, cs["B"][-1]), **sty)
        ax.plot(100 * col.R * col.r, col.B_perp(cs["A"][-1])[0], ls="--", **sty)
    ax.set(xlabel="r (cm)", title="$\\omega_e/\\omega$ (solid), |B$_r$|/B$_\\omega$ (dashed), end", ylim=(0, 1.1))
    vp.finish(pdf, fig, "v3 idea 7: RMF penetration in time (NumericalRMF model) on the idea-5 plasma, 50 mTorr", head, fontsize=11)


def run_cases(periods=PERIODS, fpp=FPP):
    states = {}
    cases = {}
    for key, o in CASES.items():
        if o["p"] not in states:
            states[o["p"]] = c.solve({**c.IDEAS[5], "p_mTorr": o["p"]})
        cases[key] = {**run_case(states[o["p"]], o["Bw"], periods, fpp), "label": o["label"]}
        print(key, f"Ip {cases[key]['Ip'][-1]:.0f} A, Bz0 {cases[key]['Bz0'][-1]:.1f} G, P {cases[key]['P_abs'][-1] / 1e3:.1f} kW",
              flush=True)
    return cases


if __name__ == "__main__":
    cases = run_cases()
    for key, cs in (cases.items() if "--no-video" not in sys.argv else ()):
        video(cs, c.HERE / f"v3_idea7_{key}.mp4", f"v3 idea 7: {cs['label']}, Ar 50 mTorr, idea-5 plasma")
        print("saved video", key, flush=True)
    scan, pressures, Bws = threshold_scan()
    q, f = cases["qrex"], cases["frc"]
    gq, lq = gamma_lambda(q["col"]); gf, lf = gamma_lambda(f["col"])
    rev = {p: min([b for b in Bws if scan[p, b]["Bz0"] < 0], default=np.nan) for p in pressures}
    out = c.HERE / "v3_idea7_rmf_formation.pdf"
    with PdfPages(out) as pdf:
        text = f"""Idea 7: the RMF forming (or not forming) an FRC in time

Model
  - NumericalRMF (jtpaquet/numericalrmf) integrates Milroy's 1999 fixed-ion model: Ohm's law with the Hall term, the n = 1 RMF
    vector potential and the axial field B_z(r, t) of an infinite plasma column. v3_rmf_time.py ports it to physical units with
    radial profiles: n(r) and Te from idea 5 (600 W, 50 mTorr), eta(r) = m_e (nu_en + nu_ei(r)) / (n e^2).
  - At each time step the driven current J_theta(r) = -e n omega_e r is spread along z with idea 5's density and put into the
    real geometry with the bias coils (Ampere's law, as in the GS solver). Ions at rest, density frozen during the run.
  - Check of the port against NumericalRMF itself (Milroy's case lambda = 11.07, gamma = 16.6): last page.

Q-REX (shot 4931, B_w = {B_ANT:.2f} G): gamma = omega_ce/nu_e = {gq:.2f} on the axis, lambda = R/delta = {lq:.1f}, gamma_c = {gamma_c(lq):.1f}.
  - gamma is {gamma_c(lq) / gq:.0f} times below the penetration threshold. The RMF is only partly screened (half of it reaches
    the axis), but the electrons are too collisional to follow it: omega_e/omega = 1-3 %. The current settles within about
    one RMF period: Ip = {q['Ip'][-1]:.0f} A, Bz(0,0) = {q['Bz0'][-1]:.1f} G (vacuum 17.9 G). Idea 5's steady model gives -14 A at 1.55 G.
  - The RMF power is {q['P_abs'][-1]:.0f} W, against the 600 W the density was computed for (same order; the 1D column and
    idea 4's 2D skin-effect solution differ in geometry).

Stronger RMF (B_w = {f['Bw']:.0f} G, gamma = {gf:.1f}, same plasma): the RMF penetrates within about one period, the electrons
  co-rotate, Ip = {f['Ip'][-1]:.0f} A and the field reverses: Bz(0,0) = {f['Bz0'][-1]:.1f} G, a weak FRC inside the vessel.
  The plasma would have to absorb {f['P_abs'][-1] / 1e3:.0f} kW (the density would also rise; it is frozen here).

RMF needed for reversal (page 4, idea-5 plasma at 600 W for each pressure; first B_w of the scan with Bz(0,0) < 0):
  {", ".join(f"{p} mTorr: {rev[p]:.0f} G" if np.isfinite(rev[p]) else f"{p} mTorr: > {Bws[-1]:.0f} G" for p in pressures)}.
  Lower pressure lowers the collision frequency, so gamma rises for the same B_w.

Videos (3 s per RMF period, i.e. about 750 000 times slower than real time): v3_idea7_qrex.mp4 (shot 4931's RMF) and
v3_idea7_frc.mp4 (the FRC forming).

Limits: 1D (infinite column) RMF physics with the current spread along z; only the n = 1 A_z and n = 0 B_z (Milroy's truncation),
so the bias field does not change the 1D result; ions and density frozen (real formation in Q-REX takes ~10 ms, set by
ionisation and the RMF circuit); Te uniform; no end-wall closure of the RMF current (idea 6).
"""
        vp.text_page(pdf, "v3 idea 7", text)
        for key, cs in cases.items():
            n = len(cs["t"]) - 1
            ks = [min(n, int(round(x * FPP))) for x in (0.1, 0.25, 0.5, 1, 2, PERIODS)]
            snapshots(pdf, cs, f"v3 idea 7: {cs['label']}. Driven current and flux surfaces in time", ks)
        scan_page(pdf, scan, pressures, Bws)
        err = validation_page(pdf)
    print("saved", out, "max rel. difference vs NumericalRMF", err)
