"""v3 idea 8: the density set by the power the RMF actually deposits.

Idea 7 froze the plasma of idea 5 at 600 W and changed only the RMF amplitude B_w. A stronger RMF deposits more power,
which ionises more gas, which raises the density and the electron-ion collisions. Here the two are closed: for a given
B_w (the antenna current), the absorbed power P_in of idea 5 (density and Te from the particle and power balance) is
iterated until it equals the power the time-dependent RMF column of idea 7 deposits in that plasma (secant on log P).
The scan over B_w and pressure gives the RMF, antenna current and power needed to reverse the field in Q-REX.

Run:  python v3/v3_idea8_self_consistent.py   ->  v3/v3_idea8_self_consistent.pdf   (about 20 minutes)
"""
import json
import sys
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import NullFormatter
from scipy.optimize import brentq
import v3_core as c
import v3_plots as vp
import v3_rmf_time as rt
import v3_idea7_rmf_formation as i7

CAL = 0.163                                 # RMF at the centre per antenna ampere [G/A] (B_ANT = 9.0 A x CAL)
SUPPLY = 600.0                              # RMF supply limit [W]
PRESSURES = (5, 10, 20, 50)                 # mTorr (at 2 mTorr idea 5 fails below about 100 W)
BWS = (i7.B_ANT, 3, 5, 10, 20, 30, 50)      # vacuum RMF amplitude [G]
PERIODS = 12                                # RMF periods to steady state (idea 7)
SCAN = c.HERE / "v3_idea8_scan.json"        # the scan, saved for v3_summary


def driven(st5, Bw, periods=PERIODS):
    """Idea-5 plasma + the RMF column of idea 7 run to steady state: the 2D state of the driven current (idea 7)."""
    col = rt.column_from_state(st5, Bw * 1e-4)
    t, A, B = col.run(periods, frames_per_period=1)
    f = rt.to_2d(st5, col, B[-1])
    return {**st5, **f, "col": col, "a": A[-1], "Bc": B[-1], "st5": st5, "B_w": Bw * 1e-4,
            "we_col": rt.omega_ratio(col, B[-1])}


def self_consistent(p, Bw, P0=300.0, start=None, tol=0.005, maxit=25):
    """P_in (idea 5) = P_abs (RMF column), g(x) = log P_abs(e^x) - x = 0 with x = log P_in. Fixed-point steps P <- P_abs
    until g changes sign, then Brent's method in the bracket. The fixed-point steps go to a stable root (where P_abs grows
    slower than P_in): above a certain B_w, P_abs grows faster than P_in (more electrons carry more current), the density
    runs away, and a secant from below would step the wrong way. 'hist' keeps the outer iterations (page 1)."""
    hist, memo = [], {"start": start}

    def g(x):
        st5 = c.solve({**c.IDEAS[5], "p_mTorr": p, "P_in": np.exp(x)}, start=memo["start"], maxit=1500)
        s = driven(st5, Bw)
        memo.update(start=st5, s=s)
        gx = np.log(s["P_abs"]) - x
        hist.append(dict(err=abs(gx), Te=st5["Te"], B_w=Bw, we_max=np.nanmax(s["we_col"]), n_O=st5["n_O"], Ip=s["Ip"]))
        return gx

    x, lo, hi, prev = np.log(P0), None, None, None
    for it in range(maxit):
        gx = g(x)
        if abs(gx) < tol:
            break
        if gx > 0:
            lo = x
        else:
            hi = x
        if lo is not None and hi is not None:
            brentq(g, min(lo, hi), max(lo, hi), xtol=tol / 2, maxiter=maxit)
            break
        step = gx                                    # fixed-point step; the secant, 10 % long, if it points the same way
        if prev is not None and gx != prev[1]:
            sec = -gx * (x - prev[0]) / (gx - prev[1])
            if sec * gx > 0:
                step = 1.1 * sec
        prev = (x, gx)
        x += float(np.clip(step, -2.0, 2.0))
    s = memo["s"]
    s["hist"] = {k: [h[k] for h in hist] for k in hist[0]}
    s["sc_converged"] = hist[-1]["err"] < 0.02
    return s


def gamma_lambda(s):
    return i7.gamma_lambda(s["col"])


def row(s):
    g, lam = gamma_lambda(s)
    return dict(P=s["P_abs"], Ip=s["Ip"], Bz0=s["Bz0"], n=s["n_O"], Te=s["Te"], gam=g, gc=i7.gamma_c(lam),
                we=np.nanmax(s["we_col"]), ok=s.get("sc_converged", True))


def scan(pressures=PRESSURES, Bws=BWS):
    """Self-consistent (density from the absorbed power) and frozen (idea 7: plasma of idea 5 at 600 W) for each point."""
    sc, fr = {}, {}
    for p in pressures:
        st600 = c.solve({**c.IDEAS[5], "p_mTorr": p})
        start, P = None, 300.0
        for Bw in Bws:
            fr[p, Bw] = row(driven(st600, Bw))
            try:
                s = self_consistent(p, Bw, P, start)
            except Exception as ex:                      # idea 5 failing at some P_in: a gap in the scan
                print(f"{p} mTorr, B_w {Bw:.2f} G failed: {ex}", flush=True)
                sc[p, Bw] = {k: np.nan for k in fr[p, Bw]}
                continue
            sc[p, Bw] = row(s)
            start, P = s["st5"], s["P_abs"]
            r = sc[p, Bw]
            print(f"{p:4.0f} mTorr, B_w {Bw:5.2f} G: P {r['P']:9.0f} W, n_max {r['n']:.2e}, Te {r['Te']:.2f} eV, gamma {r['gam']:.2f} "
                  f"(gamma_c {r['gc']:.2f}), Ip {r['Ip']:6.0f} A, Bz(0,0) {r['Bz0']:5.1f} G   frozen: Ip {fr[p, Bw]['Ip']:6.0f} A, "
                  f"Bz(0,0) {fr[p, Bw]['Bz0']:5.1f} G" + ("" if r["ok"] else "  (P not converged)"), flush=True)
    return sc, fr


def save_scan(sc, fr):
    rows = lambda d: [{"p": p, "Bw": B, **{k: float(v) for k, v in r.items()}} for (p, B), r in d.items()]
    SCAN.write_text(json.dumps({"self_consistent": rows(sc), "frozen": rows(fr)}, indent=0))


def load_scan():
    d = json.loads(SCAN.read_text())
    back = lambda rows: {(r["p"], r["Bw"]): {k: v for k, v in r.items() if k not in ("p", "Bw")} for r in rows}
    return back(d["self_consistent"]), back(d["frozen"])


def threshold(sc, p, Bws=BWS):
    """B_w where Bz(0,0) crosses zero (linear in log B_w between scan points), and P there; nan if no reversal."""
    b = np.log(Bws); y = np.array([sc[p, B]["Bz0"] for B in Bws]); P = np.log([sc[p, B]["P"] for B in Bws])
    k = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0))
    if not k.size:
        return np.nan, np.nan
    k = k[0]; f = y[k] / (y[k] - y[k + 1])
    return np.exp(b[k] + f * (b[k + 1] - b[k])), np.exp(P[k] + f * (P[k + 1] - P[k]))


def ip_exponent(sc, p, Bws=BWS):
    """d log|Ip| / d log B_w between the last three scan points."""
    b, I = np.log(Bws[-3:]), np.log([abs(sc[p, B]["Ip"]) for B in Bws[-3:]])
    return np.polyfit(b, I, 1)[0]


def antenna_axis(ax):
    top = ax.secondary_xaxis("top", functions=(lambda B: B / CAL, lambda I: I * CAL))
    top.set_xlabel("antenna current (A)", fontsize=8)


def scan_page(pdf, sc, fr, pressures=PRESSURES, Bws=BWS, title="v3 idea 8"):
    fig, gs = vp.new_page(2, 2)
    cols = dict(zip(pressures, ("#7c3aed", "#0891b2", "#16a34a", "#1f4e79")))
    panels = (("Bz0", "B$_z$(0,0) (G): solid self-consistent density, dashed idea 7 (600 W plasma)", 1, "linear"),
              ("Ip", "|I$_p$| (A)", -1, "log"), ("P", "Absorbed RMF power (W)", 1, "log"), ("n", "n$_{max}$ (m$^{-3}$)", 1, "log"))
    for j, (key, lab, f, ysc) in enumerate(panels):
        ax = fig.add_subplot(gs[j // 2, j % 2])
        for p in pressures:
            ax.plot(Bws, [f * sc[p, B][key] for B in Bws], "o-", ms=3, color=cols[p], label=f"{p} mTorr")
            if key in ("Bz0", "Ip"):
                ax.plot(Bws, [f * fr[p, B][key] for B in Bws], "--", lw=0.9, color=cols[p])
        if key == "Bz0":
            ax.axhline(0, color="0.5", lw=0.7)
        if key == "P":
            ax.axhline(SUPPLY, color="#c2410c", ls=":", lw=1.2, label="Q-REX supply (600 W)")
        ax.axvline(i7.B_ANT, color="#c2410c", lw=1.0, label="antenna, shot 4931" if j == 0 else None)
        ax.set(xscale="log", yscale=ysc, xlabel="B$_\\omega$, vacuum (G)", title=lab)
        ax.set_xticks(Bws, [f"{b:.3g}" for b in Bws]); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.3, which="both"); antenna_axis(ax)
        if j in (0, 2):
            ax.legend(frameon=False, fontsize=7.5)
    vp.save_page(pdf, fig, f"{title}: RMF needed for reversal when the density follows the absorbed power")


def state_page(pdf, s, label):
    """Idea-7 style detail of one self-consistent state: 2D map of the driven current, RMF penetration, midplane Bz."""
    fig, gs = vp.new_page(1, 3, width_ratios=[1.1, 1, 1])
    case = dict(frames=[s], t=np.zeros(1), col=s["col"], A=[s["a"]], st=s["st5"])
    ax = fig.add_subplot(gs[0, 0])
    pc = i7.map_2d(ax, case, 0, np.abs(s["Jt"]).max() or 1.0, title=False)
    ax.set_title(f"Driven current J$_\\theta$ and flux surfaces (red: separatrix)\nI$_p$ = {s['Ip']:.0f} A, B$_z$(0,0) = {s['Bz0']:.1f} G",
                 fontsize=9)
    fig.colorbar(pc, ax=ax, shrink=0.6, label="J$_\\theta$ (kA/m$^2$)")
    col = s["col"]
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(100 * col.R * col.r, col.B_perp(s["a"])[0], color="#0891b2", label="|B$_r$|/B$_\\omega$ (RMF reaching r)")
    ax.plot(100 * col.R * col.r, s["we_col"], color="#16a34a", label="$\\omega_e/\\omega$")
    ax.plot(100 * col.R * col.r, col.n / col.n.max(), color="0.5", ls=":", label="n / n$_{max}$")
    g, lam = gamma_lambda(s)
    ax.set(xlabel="r (cm), midplane", ylim=(0, 1.15),
           title=f"RMF penetration: $\\gamma$ = {g:.2f}, $\\gamma_c$ = {i7.gamma_c(lam):.2f} (axis), T$_e$ = {s['Te']:.2f} eV")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(100 * c.r, 1e4 * c.bz(s["psi_vac"])[:, 0], "--", color=vp.C_VAC, label="vacuum (bias coils)")
    ax.plot(100 * c.r, 1e4 * s["Bz"][:, 0], color=vp.C_NEW, lw=1.6, label="with the driven current")
    ax.axhline(0, color="0.6", lw=0.7); ax.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
    ax.set(xlabel="r (cm), midplane", ylabel="B$_z$ (G)", title="Axial field at the midplane")
    ax.legend(frameon=False, fontsize=8)
    vp.save_page(pdf, fig, f"v3 idea 8: {label}, P = {s['P_abs'] / 1e3:.3g} kW absorbed, n$_{{max}}$ = {s['n_O']:.2g} m$^{{-3}}$")


def summary_page(pdf, sc, fr, pressures=PRESSURES, Bws=BWS, head=None):
    """One page for v3_summary: the scan, the threshold, and the conclusion (with head, v3_overview: |Ip| instead)."""
    fig, gs = vp.new_page(1, 3, width_ratios=[1, 1, 1] if head else [1, 1, 0.9])
    cols = dict(zip(pressures, ("#7c3aed", "#0891b2", "#16a34a", "#1f4e79")))
    panels = (("Bz0", "B$_z$(0,0) (G), steady", 1), ("P", "Absorbed RMF power (W)", 1))
    for j, (key, lab, f) in enumerate(panels + ((("Ip", "|I$_p$| (A)", -1),) if head else ())):
        ax = fig.add_subplot(gs[0, j])
        for p in pressures:
            ax.plot(Bws, [f * sc[p, B][key] for B in Bws], "o-", ms=3, color=cols[p], label=f"{p} mTorr")
            if key != "P":
                ax.plot(Bws, [f * fr[p, B][key] for B in Bws], "--", lw=0.9, color=cols[p])
        ax.axvline(i7.B_ANT, color="#c2410c", lw=1.0)
        if key == "Bz0":
            ax.axhline(0, color="0.5", lw=0.7); ax.legend(frameon=False, fontsize=8)
        else:
            ax.set_yscale("log")
        if key == "P":
            ax.axhline(SUPPLY, color="#c2410c", ls=":", lw=1.2)
        ax.set(xscale="log", xlabel="B$_\\omega$, vacuum (G)", title=lab)
        ax.set_xticks(Bws, [f"{b:.3g}" for b in Bws]); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.3, which="both"); antenna_axis(ax)
    if not head:
        ax = fig.add_subplot(gs[0, 2]); ax.axis("off")
        ax.text(0, 1, conclusion(sc, fr, pressures, Bws), va="top", ha="left", fontsize=8.5, transform=ax.transAxes, linespacing=1.35)
    vp.finish(pdf, fig, "v3 idea 8: density set by the absorbed RMF power (solid), against idea 7's frozen 600 W plasma (dashed)",
              head, fontsize=11)


def conclusion(sc, fr, pressures=PRESSURES, Bws=BWS):
    q = sc[50, Bws[0]] if (50, Bws[0]) in sc else sc[pressures[-1], Bws[0]]
    lines = ["What changed",
             "- Idea 7's RMF column, but the density is no longer",
             "  frozen: idea 5's power balance is solved with the",
             "  power the RMF deposits (P_in = P_abs, secant).", "",
             "Result",
             f"- Shot 4931 ({i7.B_ANT:.2f} G, 50 mTorr): P = {q['P']:.0f} W absorbed,",
             f"  n_max = {q['n']:.1e}, Ip = {q['Ip']:.0f} A. No FRC.",
             "- Reversal (Bz(0,0) < 0) needs:"]
    for p in pressures:
        Bt, Pt = threshold(sc, p, Bws)
        lines.append(f"    {p:2.0f} mTorr: " + (f"B_w = {Bt:.0f} G ({Bt / CAL:.0f} A), P = {Pt / 1e3:.0f} kW" if np.isfinite(Bt)
                                                 else f"none up to {Bws[-1]:.0f} G"))
    lines += ["- More RMF deposits more power, the density",
              "  rises and the electrons collide more: the",
              f"  driven current grows as about B_w^{ip_exponent(sc, pressures[-1], Bws):.1f} ({pressures[-1]} mTorr).",
              "  Frozen at 600 W (dashed), the low-pressure",
              "  plasmas lacked the electrons to carry it.",
              f"- Q-REX's {SUPPLY:.0f} W supply is far from any of these."]
    return "\n".join(lines)


if __name__ == "__main__":
    v2 = c.load_v2()
    if "--replot" in sys.argv:                  # redraw from the saved scan (the full states below are recomputed)
        sc, fr = load_scan()
    else:
        sc, fr = scan()
        save_scan(sc, fr)
    P_rev = min((threshold(sc, p)[1] for p in PRESSURES if np.isfinite(threshold(sc, p)[0])), default=np.nan)
    # the two states shown in full: shot 4931's RMF at 50 mTorr, and the first reversed point of the lowest pressure that reverses
    s_q = self_consistent(50, i7.B_ANT)
    s_q7 = driven(c.solve({**c.IDEAS[5], "p_mTorr": 50}), i7.B_ANT)
    rev = [(p, B) for p in PRESSURES for B in BWS if sc[p, B]["Bz0"] < 0]
    pr, Br = min(rev, key=lambda pb: (sc[pb]["P"], pb[0])) if rev else (PRESSURES[0], BWS[-1])
    s_r = self_consistent(pr, Br, sc[pr, Br]["P"])
    s_r7 = driven(c.solve({**c.IDEAS[5], "p_mTorr": pr}), Br)
    for s, name in ((s_q, "idea 8, shot 4931"), (s_r, f"idea 8, {pr} mTorr, {Br:.0f} G")):
        print(f"{name}: P {s['P_abs']:.0f} W, n_max {s['n_O']:.2e}, Te {s['Te']:.2f} eV, Ip {s['Ip']:.0f} A, Bz0 {s['Bz0']:.1f} G")
    text = f"""Idea 8: the density set by the power the RMF deposits

Model
  - Idea 7 put the time-dependent RMF (NumericalRMF, Milroy 1999) on idea 5's plasma at 600 W and raised B_w with the density
    frozen. A stronger RMF deposits more power, which ionises more gas: the density and the electron-ion collisions rise.
  - Here, for each B_w, idea 5 (particle balance, Bohm wall, power -> density and Te) is solved with the power that the RMF column
    deposits in that same plasma, P_in = P_abs = omega x friction torque (fixed-point steps P <- P_abs, then Brent's method
    on log P once the root is bracketed: 3-10 outer iterations; a secant fails where P_abs grows faster than P).
  - Page 1 (and 3): the outer iterations replace the Picard history. The density shape and the GS force balance are still
    idea 5's (with its own RMF and omega_e(psi)); the column only sets the driven current and its field (as in idea 7).

Shot 4931 (B_w = {i7.B_ANT:.2f} G, 50 mTorr): the RMF deposits {s_q['P_abs']:.0f} W (idea 5 assumed 600 W): n_max = {s_q['n_O']:.2e} m^-3
  (idea 5: {s_q7['n_O']:.2e}), Ip = {s_q['Ip']:.0f} A, Bz(0,0) = {s_q['Bz0']:.1f} G. Idea 5 needed 1.55 G for 600 W with its 2D skin
  effect; the 1D column needs more, so the two RMF models agree on the power within a factor of about 2.

Scan (page 4): {"; ".join(f"{p} mTorr: " + (f"reverses at {threshold(sc, p)[0]:.0f} G, {threshold(sc, p)[1] / 1e3:.0f} kW" if np.isfinite(threshold(sc, p)[0]) else f"no reversal up to {BWS[-1]:.0f} G") for p in PRESSURES)}.
  - The absorbed power grows as about B_w^2 and the density with it, so gamma = omega_ce/nu_e (with nu_ei ~ n) grows slowly and
    Ip only as about B_w^{ip_exponent(sc, 50):.1f} at 50 mTorr. Idea 7, with the density frozen at 600 W, reversed at 50 mTorr from 20 G
    but not at lower pressure (too few electrons to carry the current). With the density following the power, the pressures
    that reverse up to {BWS[-1]:.0f} G are: {", ".join(str(p) for p in PRESSURES if np.isfinite(threshold(sc, p)[0])) or "none"} mTorr.
  - Reversal needs {P_rev / 1e3:.0f} kW or more: {P_rev / SUPPLY:.0f} times Q-REX's {SUPPLY:.0f} W supply.

Limits: same as idea 7 (1D column, ions at rest, Te uniform, no end-wall closure), and the density shape comes from idea 5's RMF
model, not from the column. Steady states only: the formation in time, with the density building up, is idea 9.
"""
    out = c.HERE / "v3_idea8_self_consistent.pdf"
    with PdfPages(out) as pdf:
        vp.text_page(pdf, "v3 idea 8", text)
        vp.page1(pdf, s_q, v2, f"v3 idea 8: shot 4931's RMF ({i7.B_ANT:.2f} G), 50 mTorr, density from the absorbed power",
                 prev=s_q7, prev_label="idea 7 (600 W plasma)", label="idea 8")
        vp.page1(pdf, s_r, v2, f"v3 idea 8: {pr} mTorr, B$_\\omega$ = {Br:.0f} G (first reversed point of the scan)",
                 prev=s_r7, prev_label="idea 7 (600 W plasma)", label="idea 8")
        scan_page(pdf, sc, fr)
        state_page(pdf, s_r, f"{pr} mTorr, B$_\\omega$ = {Br:.0f} G")
        summary_page(pdf, sc, fr)
    print("saved", out)
