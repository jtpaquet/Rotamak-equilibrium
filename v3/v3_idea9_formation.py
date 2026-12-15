"""v3 idea 9: the FRC forming on the time scale of the plasma (milliseconds), as the RMF ionises the gas.

Idea 7 followed the RMF for a few RMF periods (microseconds) with the density frozen; idea 8 found the steady states in
which the density is set by the power the RMF deposits. Between the two: the particle inventory N grows from a seed as
    dN/dt = S - N / tau_p,   S = P_abs / (e E_T)    =>    dP/dt = (P_abs(P) - P) / tau_p(P)
with P = e E_T N / tau_p, the power idea 5 needs to hold the density (E_T, tau_p from idea 5 at each P). The RMF settles in
a few microseconds, so at each density the RMF column of idea 7 is in steady state (P_abs, driven current, its field).
P_abs(P), tau_p(P) and the 2D states are computed once on a log grid of P (from the seed past the steady state of idea 8),
then the equation is integrated on that table and the video frames are interpolated between its states.

Run:  python v3/v3_idea9_formation.py   ->  v3/v3_idea9_formation.pdf, v3/v3_idea9_*.mp4, v3/v3_idea9_traces.json
      (about 30 minutes, needs ffmpeg)
"""
import json
import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_pdf import PdfPages
from scipy.integrate import solve_ivp
import v3_core as c
import v3_plots as vp
import v3_idea7_rmf_formation as i7
import v3_idea8_self_consistent as i8

CASES = {"qrex": dict(p=50, Bw=i7.B_ANT, P_seed=60.0, label=f"Q-REX: B$_\\omega$ = {i7.B_ANT:.2f} G (shot 4931), Ar 50 mTorr"),
         "frc": dict(p=5, Bw=30.0, P_seed=100.0, label="B$_\\omega$ = 30 G, Ar 5 mTorr")}
STEP = 1.35                                  # ratio of successive P on the table
NFRAMES, FPS = 150, 25                       # video: 6 s
TRACES = c.HERE / "v3_idea9_traces.json"     # time traces, for v3_summary
CACHE = c.HERE / "v3_idea9_cases.pkl"        # the computed cases (not in git): --replot redraws without recomputing


def table(p, Bw, P_seed):
    """2D states (idea 8's `driven`) on P = P_seed STEP^k, up to two steps past the first P with P_abs < P."""
    rows, st, past = [], None, 0
    P = P_seed
    while past < 2 and len(rows) < 40:
        st = c.solve({**c.IDEAS[5], "p_mTorr": p, "P_in": P}, start=st, maxit=1500)
        s = i8.driven(st, Bw)
        s["P_in"] = P
        rows.append(s)
        print(f"  {p} mTorr, {Bw:.2f} G: P_in {P:9.1f} W -> P_abs {s['P_abs']:9.1f} W, n_max {st['n_O']:.2e}, tau_p "
              f"{1e3 * st['tau_p']:.3f} ms, Ip {s['Ip']:6.0f} A, Bz(0,0) {s['Bz0']:5.1f} G", flush=True)
        past += s["P_abs"] < P
        P *= STEP
    return rows


def integrate(rows, t_max=None):
    """dP/dt = (P_abs - P) / tau_p on the table (linear in log P), from the seed until P is within 0.5 % of P_abs."""
    lP = np.log([r["P_in"] for r in rows])
    lA = np.log([r["P_abs"] for r in rows])
    lt = np.log([r["tau_p"] for r in rows])
    f = lambda t, y: [(np.exp(np.interp(y[0], lP, lA) - y[0]) - 1) / np.exp(np.interp(y[0], lP, lt))]
    done = lambda t, y: np.interp(y[0], lP, lA) - y[0] - 0.005 * np.sign(lA[0] - lP[0])
    done.terminal = True
    t_max = t_max or 40 * max(r["tau_p"] for r in rows)
    sol = solve_ivp(f, (0, t_max), [lP[0]], events=done, max_step=0.05 * min(r["tau_p"] for r in rows), rtol=1e-6, atol=1e-9)
    t_end = sol.t[-1] * 1.15                                     # a little time at the steady state
    t = np.linspace(0, t_end, NFRAMES)
    sol2 = solve_ivp(f, (0, t_end), [lP[0]], t_eval=t, max_step=0.05 * min(r["tau_p"] for r in rows), rtol=1e-6, atol=1e-9)
    return t, sol2.y[0], lP


def frame(rows, lP, y):
    """State at log P = y, linear between the two table states around it (2D fields, column profiles, numbers)."""
    k = int(np.clip(np.searchsorted(lP, y) - 1, 0, len(lP) - 2))
    w = float(np.clip((y - lP[k]) / (lP[k + 1] - lP[k]), 0, 1))
    a, b = rows[k], rows[k + 1]
    mix = lambda key: (1 - w) * np.asarray(a[key]) + w * np.asarray(b[key])
    out = {key: mix(key) for key in ("Jt", "psi", "Bz", "n", "Ip", "Bz0", "P_abs", "n_O", "tau_p", "we_col")}
    out["Br_col"] = (1 - w) * a["col"].B_perp(a["a"])[0] + w * b["col"].B_perp(b["a"])[0]
    out["P_in"] = np.exp(y)
    return out


def run_case(p, Bw, P_seed, label):
    rows = table(p, Bw, P_seed)
    t, y, lP = integrate(rows)
    frames = [frame(rows, lP, yy) for yy in y]
    traces = {key: np.array([f[key] for f in frames]) for key in ("Ip", "Bz0", "P_abs", "n_O", "P_in")}
    return dict(rows=rows, t=t, frames=frames, lP=lP, label=label, p=p, Bw=Bw, **traces)


def map_2d(ax, f, Jmax, title=None):
    """Idea 7's map of the driven current and flux surfaces for an interpolated frame."""
    pc = i7.map_2d(ax, dict(frames=[f]), 0, Jmax, title=False)
    if title:
        ax.set_title(title, fontsize=9)
    return pc


def reversal_time(case):
    k = np.flatnonzero(case["Bz0"] < 0)
    return case["t"][k[0]] if k.size else np.nan


def draw_frame(fig, case, k, Jmax, nmax):
    f, t = case["frames"][k], 1e3 * case["t"]
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    pc = map_2d(ax, f, Jmax, "Driven current J$_\\theta$ (colour) and flux surfaces\nred: separatrix (reversed field)")
    fig.colorbar(pc, ax=ax, shrink=0.6, label="J$_\\theta$ (kA/m$^2$)")
    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(100 * c.rv, case["frames"][-1]["n"][:c.nr_v, 0], color="0.75", label="end")
    ax.semilogy(100 * c.rv, f["n"][:c.nr_v, 0], color="#1f4e79", lw=1.6, label="now")
    ax.set(xlabel="r (cm), midplane", ylabel="n (m$^{-3}$)", ylim=(nmax * 1e-3, nmax * 2),
           title=f"Density: n$_{{max}}$ = {f['n_O']:.2g} m$^{{-3}}$, RMF absorbed {f['P_abs']:.3g} W")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(100 * c.r, 1e4 * c.bz(case["rows"][0]["psi_vac"])[:, 0], "--", color=vp.C_VAC, label="vacuum (bias coils)")
    ax.plot(100 * c.r, 1e4 * f["Bz"][:, 0], color=vp.C_NEW, lw=1.6, label="with the driven current")
    ax.axhline(0, color="0.6", lw=0.7); ax.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
    lo = min(-5, 1e4 * min(fr["Bz"][:, 0].min() for fr in case["frames"]) - 2)
    ax.set(xlabel="r (cm), midplane", ylabel="B$_z$ (G)", title="Axial field at the midplane", ylim=(lo, 20))
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[1, 1])
    col = case["rows"][0]["col"]
    ax.plot(100 * col.R * col.r, f["Br_col"], color="#0891b2", label="|B$_r$|/B$_\\omega$ (RMF reaching r)")
    ax.plot(100 * col.R * col.r, f["we_col"], color="#16a34a", label="$\\omega_e/\\omega$ (electron rotation)")
    ax.set(xlabel="r (cm), midplane", ylim=(0, 1.1), title="RMF penetration and electron rotation")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(t, case["Bz0"], color="0.75"); ax.plot(t[:k + 1], case["Bz0"][:k + 1], color="#7c3aed", lw=1.6)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set(xlabel="t (ms)", ylabel="B$_z$(0,0) (G)", title="Field at the centre and plasma current")
    ax.yaxis.label.set_color("#7c3aed")
    ax2 = ax.twinx()
    ax2.plot(t, -case["Ip"], color="0.85"); ax2.plot(t[:k + 1], -case["Ip"][:k + 1], color="#dc2626", lw=1.6)
    ax2.set_ylabel("|I$_p$| (A)", color="#dc2626")
    fig.suptitle(f"v3 idea 9: {case['label']}, density building up from a seed   t = {t[k]:5.2f} ms", fontsize=11)


def video(case, path):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, layout="constrained")
    Jmax = max(np.abs(f["Jt"]).max() for f in case["frames"]) or 1.0
    nmax = max(f["n_O"] for f in case["frames"])
    writer = FFMpegWriter(fps=FPS, bitrate=3000)
    with writer.saving(fig, str(path), dpi=100):
        for k in range(len(case["t"])):
            fig.clf()
            draw_frame(fig, case, k, Jmax, nmax)
            writer.grab_frame()
    plt.close(fig)


def snapshots(pdf, case, n=6):
    """2D maps at n times, then the time traces."""
    fig, gs = vp.new_page(2, n, height_ratios=[2.2, 1])
    Jmax = max(np.abs(f["Jt"]).max() for f in case["frames"]) or 1.0
    ks = np.unique(np.r_[np.round(np.linspace(0, len(case["t"]) - 1, n - 1)), np.argmax(-case["Ip"])].astype(int))
    for j, k in enumerate(ks):
        f = case["frames"][k]
        pc = map_2d(fig.add_subplot(gs[0, j]), f, Jmax, f"t = {1e3 * case['t'][k]:.2f} ms, n$_{{max}}$ = {f['n_O']:.1e}\n"
                                                          f"I$_p$ = {f['Ip']:.0f} A, B$_z$(0,0) = {f['Bz0']:.1f} G")
    fig.colorbar(pc, ax=fig.axes, shrink=0.35, label="J$_\\theta$ (kA/m$^2$)", location="right")
    t = 1e3 * case["t"]
    for j, (key, lab, fac, sc) in enumerate((("n_O", "n$_{max}$ (m$^{-3}$)", 1, "log"), ("P_abs", "RMF power absorbed (W)", 1, "log"),
                                             ("Ip", "|I$_p$| (A)", -1, "linear"), ("Bz0", "B$_z$(0,0) (G)", 1, "linear"))):
        ax = fig.add_subplot(gs[1, (j * n) // 4:((j + 1) * n) // 4])
        ax.plot(t, fac * case[key], color=("#1f4e79", "#0891b2", "#dc2626", "#7c3aed")[j])
        if key == "Bz0":
            ax.axhline(0, color="0.6", lw=0.7)
        ax.set(xlabel="t (ms)", title=lab, yscale=sc); ax.grid(alpha=0.3)
    vp.save_page(pdf, fig, f"v3 idea 9: {case['label']}: formation as the RMF ionises the gas")


def growth_page(pdf, cases):
    """The table: P_abs against P (steady state where they cross), and tau_p."""
    fig, gs = vp.new_page(1, 2)
    ax = fig.add_subplot(gs[0, 0])
    for key, color in (("qrex", vp.C_V2), ("frc", vp.C_NEW)):
        cs = cases[key]
        P = np.array([r["P_in"] for r in cs["rows"]]); A = np.array([r["P_abs"] for r in cs["rows"]])
        ax.loglog(P, A, "o-", ms=3, color=color, label=cs["label"])
    lim = ax.get_xlim()
    ax.loglog(lim, lim, color="0.5", ls="--", lw=0.8, label="P$_{abs}$ = P: steady state")
    ax.set(xlabel="P = power the density needs (W)  ~  particle inventory", ylabel="RMF power absorbed at that density (W)",
           title="Growth: the density rises while the RMF deposits more than the plasma loses")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs[0, 1])
    for key, color in (("qrex", vp.C_V2), ("frc", vp.C_NEW)):
        cs = cases[key]
        ax.semilogx([r["P_in"] for r in cs["rows"]], [1e3 * r["tau_p"] for r in cs["rows"]], "o-", ms=3, color=color, label=cs["label"])
    ax.set(xlabel="P (W)", ylabel="ms", title="Particle confinement time tau_p (idea 5)"); ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3, which="both")
    vp.save_page(pdf, fig, "v3 idea 9: the growth law dP/dt = (P$_{abs}$ - P)/$\\tau_p$ on the table of steady RMF states")


def save_traces(cases):
    TRACES.write_text(json.dumps({k: dict(label=cs["label"], p=cs["p"], Bw=cs["Bw"], t=cs["t"].tolist(),
                                          **{q: np.asarray(cs[q]).tolist() for q in ("Ip", "Bz0", "P_abs", "n_O")})
                                  for k, cs in cases.items()}))


def summary_page(pdf, head=None):
    """One page for v3_summary, from the saved time traces (with head, v3_overview: the traces only)."""
    d = json.loads(TRACES.read_text())
    fig, gs = vp.new_page(2, 2) if head else vp.new_page(2, 3, width_ratios=[1, 1, 1.1])
    for j, (key, lab, fac, sc) in enumerate((("n_O", "n$_{max}$ (m$^{-3}$)", 1, "log"), ("P_abs", "RMF power absorbed (W)", 1, "log"),
                                             ("Ip", "|I$_p$| (A)", -1, "log"), ("Bz0", "B$_z$(0,0) (G)", 1, "linear"))):
        ax = fig.add_subplot(gs[j // 2, j % 2])
        for k, color in (("qrex", vp.C_V2), ("frc", vp.C_NEW)):
            ax.plot(1e3 * np.array(d[k]["t"][1:]), fac * np.array(d[k][key][1:]), color=color, label=d[k]["label"])
        if key == "Bz0":
            ax.axhline(0, color="0.6", lw=0.7)
        ax.set(xlabel="t (ms), log scale (the 30 G case forms 10 times faster)", title=lab, yscale=sc, xscale="log")
        ax.grid(alpha=0.3, which="both")
        if j == 0:
            ax.legend(frameon=False, fontsize=8)
    if head:
        return vp.finish(pdf, fig, "", head)
    ax = fig.add_subplot(gs[:, 2]); ax.axis("off")
    q, f = d["qrex"], d["frc"]
    tr = [t for t, b in zip(f["t"], f["Bz0"]) if b < 0]
    txt = ("What changed\n- The density is no longer given: it grows from a seed\n  as the RMF ionises the gas, "
           "dP/dt = (P_abs - P)/tau_p,\n  P = e E_T N / tau_p. The RMF is in steady state at each\n  density (idea 7 column), "
           "the end state is idea 8's.\n\nResult\n"
           f"- Shot 4931's RMF ({q['Bw']:.2f} G, {q['p']} mTorr): the density settles\n  in about {1e3 * q['t'][-1] / 1.15:.1f} ms at "
           f"n_max = {q['n_O'][-1]:.1e}, Ip = {q['Ip'][-1]:.0f} A.\n"
           f"- {f['Bw']:.0f} G, {f['p']} mTorr: the density runs away (more electrons\n  carry more current, which absorbs more "
           f"power) to\n  n_max = {f['n_O'][-1]:.1e} and {f['P_abs'][-1] / 1e3:.0f} kW; "
           + (f"the field reverses at\n  t = {1e3 * tr[0]:.2f} ms" if tr else "no reversal") +
           f". The current overshoots to {min(f['Ip']) / 1e3:.1f} kA\n  (Bz(0,0) = {min(f['Bz0']):.0f} G) while the density "
           f"is high enough to\n  carry it and low enough to follow the RMF, then\n  settles at Bz(0,0) = {f['Bz0'][-1]:.1f} G "
           f"(idea 8).\n- Videos: v3_idea9_qrex.mp4, v3_idea9_frc.mp4")
    ax.text(0, 1, txt, va="top", ha="left", fontsize=8.5, transform=ax.transAxes, linespacing=1.35)
    vp.save_page(pdf, fig, "v3 idea 9: formation on the plasma time scale, the density building up as the RMF ionises the gas",
                 fontsize=11)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        cases = pickle.loads(CACHE.read_bytes())
    else:
        cases = {key: run_case(**o) for key, o in CASES.items()}
        CACHE.write_bytes(pickle.dumps(cases))
    save_traces(cases)
    for key, cs in cases.items():
        video(cs, c.HERE / f"v3_idea9_{key}.mp4")
        print("saved video", key, flush=True)
    v2 = c.load_v2()
    q, f = cases["qrex"], cases["frc"]
    fin = {key: i8.self_consistent(cs["p"], cs["Bw"], cs["P_abs"][-1], start=cs["rows"][-1]["st5"]) for key, cs in cases.items()}
    for key, cs in cases.items():                # page 1's history panels: the formation, frame by frame
        fin[key]["hist"] = dict(err=np.abs(np.log(cs["P_abs"] / cs["P_in"])), Te=[fin[key]["Te"]] * len(cs["t"]),
                                B_w=[cs["Bw"]] * len(cs["t"]), we_max=[np.nanmax(fr["we_col"]) for fr in cs["frames"]],
                                n_O=cs["n_O"], Ip=cs["Ip"])
    tr = reversal_time(f)
    kp = int(np.argmax(-f["Ip"]))
    text = f"""Idea 9: the FRC forming on the plasma time scale, as the RMF ionises the gas

Model
  - Idea 7 followed the RMF for microseconds with the density frozen; idea 8 found the steady states where the density is set by
    the power the RMF deposits. Here the particle inventory N grows from a seed: dN/dt = P_abs / (e E_T) - N / tau_p.
    With P = e E_T N / tau_p (the power idea 5 needs to hold that density): dP/dt = (P_abs(P) - P) / tau_p(P).
  - The RMF settles in a few microseconds (idea 7), so at each density the RMF column is in steady state. P_abs(P), tau_p(P) and
    the 2D states are computed on a log grid of P (ratio {STEP}) from the seed past idea 8's steady state; the equation is
    integrated on that table and the video frames are interpolated between its states (page 4).
  - Same physics as ideas 5 (density shape, Te, tau_p, E_T) and 7 (RMF penetration, driven current and its field).

Shot 4931's RMF ({q['Bw']:.2f} G, 50 mTorr, seed {CASES['qrex']['P_seed']:.0f} W): the density rises with tau_p = {1e3 * q['rows'][-1]['tau_p']:.1f} ms and
  settles at n_max = {q['n_O'][-1]:.2e} m^-3 within about {1e3 * q['t'][-1] / 1.15:.1f} ms; P_abs = {q['P_abs'][-1]:.0f} W, Ip = {q['Ip'][-1]:.0f} A, Bz(0,0) = {q['Bz0'][-1]:.1f} G.
  The RMF deposits less power than the plasma loses at higher density, so the inventory stops there. No FRC.

B_w = {f['Bw']:.0f} G at 5 mTorr (seed {CASES['frc']['P_seed']:.0f} W): P_abs grows faster than P (more electrons carry more current, which takes
  more power from the RMF): the density runs away from {f['n_O'][0]:.1e} to {f['n_O'][-1]:.2e} m^-3 and the absorbed power to {f['P_abs'][-1] / 1e3:.0f} kW.
  {"The field reverses at t = " + format(1e3 * tr, ".2f") + " ms" if np.isfinite(tr) else "The field does not reverse"}. The current overshoots: it peaks at Ip = {f['Ip'][kp]:.0f} A (Bz(0,0) = {f['Bz0'][kp]:.0f} G,
  n_max = {f['n_O'][kp]:.1e}, {f['P_abs'][kp] / 1e3:.0f} kW) at t = {1e3 * f['t'][kp]:.2f} ms, when there are enough electrons to carry a large current and
  they are still collisionless enough to follow the RMF. As the density keeps rising, e-i collisions and screening cut the drive
  and it settles at idea 8's state: Ip = {f['Ip'][-1]:.0f} A, Bz(0,0) = {f['Bz0'][-1]:.1f} G. (Synchronous limit at that peak density: ~9 kA.)

Videos (6 s each): v3_idea9_qrex.mp4, v3_idea9_frc.mp4. Real time: {1e3 * q['t'][-1]:.1f} ms and {1e3 * f['t'][-1]:.1f} ms.

Limits: quasi-steady RMF at each density (fine: microseconds against milliseconds); the density shape, Te, tau_p and E_T of
idea 5's steady state at each P (no transport transients); the neutral density is not depleted (at {f['n_O'][-1]:.1e} m^-3 and 5 mTorr,
the gas is {100 * f['n_O'][-1] / (5 * 0.133322 / (1.380649e-23 * 300)):.0f} % ionised at the peak: not negligible); same RMF limits as ideas 7-8.
"""
    out = c.HERE / "v3_idea9_formation.pdf"
    with PdfPages(out) as pdf:
        vp.text_page(pdf, "v3 idea 9", text)
        vp.page1(pdf, fin["frc"], v2, f"v3 idea 9: end of the formation, {f['label']} (= idea 8's steady state)",
                 prev=fin["qrex"], prev_label="end, shot 4931's RMF", label="end, 30 G", hist_label="video frame (formation in time)")
        snapshots(pdf, q); snapshots(pdf, f)
        growth_page(pdf, cases)
        summary_page(pdf)
    print("saved", out)
