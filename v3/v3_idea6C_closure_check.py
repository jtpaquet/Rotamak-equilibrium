"""v3 idea 6C (prototype): the RMF-driven n = 1 current closes inside the vessel.

The open model (idea 5) drives J_z = sigma E_z and lets it stop at the end walls. Idea 6C adds the n = 1 potential phi
that makes J = sigma_hat . (i w_s A_z z - grad phi) divergence-free with J.n = 0 at the walls (magnetised-electron
tensor in the bias field: parallel sigma, perpendicular sigma/(1 + x^2), Hall x sigma/(1 + x^2)), solved together with
A_z (v3_core: closure_ops, penetration_closed, rmf_closed). This script checks it and compares it with idea 5.

Run:  python v3/v3_idea6C_closure_check.py   ->  v3/v3_idea6C_closure_check.png   (about 10 minutes)
"""
import numpy as np, scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.optimize import brentq
from scipy.special import jv, jvp
import v3_core as c

B_ANT = 9.0 * 0.163                       # RMF amplitude from the antenna current in shot 4931 [G]
C_OPEN, C_CLOSED, C_REF = "#f47230", "#257de0", "0.45"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5})


# ---------------------------------------------------------------- 1. checks of the closure operator
def series_ratio(Rw, Zw, x, nmax=60):
    """Uniform plasma, A = B r, b = z, no Hall: phi = sum c_n J1(k_n r) sinh(kappa_n z), J1'(k_n Rw) = 0,
    kappa_n = k_n / sqrt(1 + x^2). Absorbed power closed / open = sum_n w_n (1 - tanh(kappa_n Zw) / (kappa_n Zw))."""
    ks = np.array([brentq(lambda t: jvp(1, t), a, a + np.pi) for a in 0.3 + np.pi * np.arange(nmax)
                   if jvp(1, a) * jvp(1, a + np.pi) < 0]) / Rw
    rq = np.linspace(0, Rw, 20001)
    Nn = np.array([np.trapezoid(jv(1, k * rq) ** 2 * rq, rq) for k in ks])
    bn = np.array([np.trapezoid(rq**2 * jv(1, k * rq), rq) for k in ks]) / Nn
    kap = ks / np.sqrt(1 + x**2)
    return np.sum(bn**2 * Nn / (Rw**4 / 4) * (1 - np.tanh(kap * Zw) / (kap * Zw)))


def checks():
    out = []
    w, Bw = 2 * np.pi * c.BASE["f_rmf"], 1.5e-4
    for ends, x in (("open", 0.0), ("wall", 0.0), ("wall", 3.0)):
        rr = c.Rvn
        S = c.conductivity_tensor(400 + 0 * rr, x + 0 * rr, 0 * rr, 1 + 0 * rr, hall=False)
        o = c.closure_ops(S, w + 0 * rr, c.h, ends=ends)
        RR = np.meshgrid(*o["nodes"], indexing="ij")[0]
        A = Bw * RR + 0j
        fl = c.closure_fields(o, A, c.closure_phi(o, A), 0 * rr, 1 + 0 * rr)
        ratio = np.sum(fl["torque"] * o["vol"]) / np.sum(0.5 * 400 * w * (Bw * rr) ** 2 * o["vol"])
        ref = 1.0 if ends == "open" else series_ratio(o["nodes"][0][-1], o["nodes"][1][-1], x)
        out.append(f"{'infinitely long' if ends == 'open' else 'end walls'}, x = {x:.0f}: P/P_open = {ratio:.4f} "
                   f"(exact {ref:.4f})")
    return out


# ---------------------------------------------------------------- 2. idea 5 and idea 6C
def closed_fields(st):
    """The closed n = 1 fields of a final state (as in its last Picard step)."""
    n_v = st["n_O"] * st["s"]
    return c.rmf_closed(st["psi"], st["sig"], st["nu_en"] + st["nu_ei"], np.maximum(st["w_rmf"] - st["we"], 0),
                        st["B_w"], st["P"]) if st["P"]["rmf"] == "closed" else None


def open_current(st):
    """Node current of the open model (idea 5) on a final state: J_z = i sigma w_s A_z, A_z from penetration."""
    ws = np.maximum(st["w_rmf"] - st["we"], 0)
    L, rhs, _ = c.penetration_matrix(st["sig"] * ws, st["B_w"])
    Af = np.zeros((c.Nr, c.Nz), complex); Af[1:] = c._csolve(L, rhs).reshape(c.Nr - 1, c.Nz)
    return 1j * st["sig"] * ws * Af[:c.nr_v, :c.nz_v]


def divergence(Jr, Jt, Jz):
    """(1/r) d(r J_r)/dr + i J_theta / r + dJ_z/dz on the inner vessel nodes (central differences): independent check."""
    rr = c.Rvn
    d = (np.gradient(rr * Jr, c.h, axis=0) + 1j * Jt) / np.where(rr > 0, rr, np.inf) + np.gradient(Jz, c.h, axis=1)
    return d[1:-1, 1:-1]


def vector_poisson(src, m):
    """(1/r)(r V')' - m^2 V / r^2 + V_zz = -mu0 src on the whole grid; V odd in z, zero on the outer boundary,
    regular on the axis (m = 0: V' = 0, m = 2: V = 0)."""
    Nr, Nz, h = c.Nr, c.Nz, c.h
    I, J = [a.ravel() for a in np.meshgrid(np.arange(Nr - 1), np.arange(1, Nz - 1), indexing="ij")]
    uid = -np.ones((Nr + 1, Nz), int); uid[I, J] = np.arange(I.size)
    ri = np.maximum(I, 1) * h
    ax = I == 0
    if m == 0:      # axis: (1/r)(r V')' -> 4 (V_1 - V_0) / h^2
        terms = [(I, J + 1, np.full(I.size, 1 / h**2)), (I, J - 1, np.full(I.size, 1 / h**2)),
                 (I, J, np.where(ax, -4 / h**2, -2 / h**2) - 2 / h**2),
                 (I + 1, J, np.where(ax, 4 / h**2, 1 / h**2 + 1 / (2 * h * ri))),
                 (np.maximum(I - 1, 0), J, np.where(ax, 0.0, 1 / h**2 - 1 / (2 * h * ri)))]
    else:           # axis: V = 0
        terms = [(I, J + 1, np.where(ax, 0, 1 / h**2)), (I, J - 1, np.where(ax, 0, 1 / h**2)),
                 (I, J, np.where(ax, 1.0, -4 / h**2 - m**2 / ri**2)),
                 (I + 1, J, np.where(ax, 0, 1 / h**2 + 1 / (2 * h * ri))),
                 (np.maximum(I - 1, 0), J, np.where(ax, 0, 1 / h**2 - 1 / (2 * h * ri)))]
    rows, cols, vals = [], [], []
    for ii, jj, v in terms:
        ok = uid[ii, jj] >= 0
        rows.append(np.flatnonzero(ok)); cols.append(uid[ii, jj][ok]); vals.append(v[ok])
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(I.size, I.size))
    f = np.zeros((Nr, Nz), complex); f[:c.nr_v, :c.nz_v] = -c.mu0 * src
    sol = np.zeros((Nr, Nz), complex); sol[I, J] = c._csolve(M, np.where(ax & (m > 0), 0, f[I, J]))
    return sol


def closing_field(cl, st):
    """Field of the closing currents J_r, J_theta, which the model leaves out: A_r, A_theta from lap A = -mu0 J
    (Coulomb gauge, Cartesian components: m = 0 for J_r - i J_theta, m = 2 for J_r + i J_theta). Returns the ratio of the
    inductive to the electrostatic emf along the closing current, and the change of the total torque, r <J_z dB_r - J_r dB_z>."""
    W0 = vector_poisson(cl["J"][0] - 1j * cl["J"][1], 0)
    W2 = vector_poisson(cl["J"][0] + 1j * cl["J"][1], 2)
    Ar, At = (W0 + W2) / 2, (W2 - W0) / 2j
    ws = np.maximum(st["w_rmf"] - st["we"], 0)
    rr, A_v = c.Rvn, cl["A"][:c.nr_v, :c.nz_v]
    v = lambda F: F[:c.nr_v, :c.nz_v]
    grad_phi = [1j * ws * A_v * (k == 2) - (cl["ops"]["Pn"] @ cl["Eq"][k]).reshape(c.nr_v, c.nz_v) for k in range(2)]
    Jr, Jt, Jz = cl["J"]
    emf_ind = np.sum((np.conj(Jr) * 1j * ws * v(Ar) + np.conj(Jt) * 1j * ws * v(At)) * c.Vcv)
    emf_es = np.sum((np.conj(Jr) * grad_phi[0] + np.conj(Jt) * grad_phi[1]) * c.Vcv)
    dBr = -v(np.gradient(At, c.h, axis=1))
    dBz = (v(np.gradient(c.R * At, c.h, axis=0)) - 1j * v(Ar)) / np.where(rr > 0, rr, np.inf)
    dT = 0.5 * rr * np.real(Jz * np.conj(dBr) - Jr * np.conj(dBz))
    return abs(emf_ind) / abs(emf_es), np.sum(dT * c.Vcv) / np.sum(cl["torque"] * c.Vcv)


def main():
    lines = checks()
    for line in lines:
        print("check:", line)
    s5 = c.solve(c.IDEAS[5]); print(c.summary(s5, "idea 5 "))
    s6 = c.solve(c.IDEAS["6C"]); print(c.summary(s6, "idea 6C"))
    cl = closed_fields(s6)
    Jo = open_current(s6)                                    # open current on the idea 6C state
    Jo5 = open_current(s5)
    w = s6["w_rmf"]
    Vol = 4 * np.pi * c.Vcv
    Pt = np.sum(cl["torque"] * w * Vol)
    Pq = 4 * np.pi * np.sum(cl["diss_q"] * cl["ops"]["W"])
    P_rot = np.sum(cl["torque"] * s6["we"] * Vol)
    print(f"power shares at 600 W: parallel current {np.sum(cl['p_par'] * Vol) / Pt:.3f}, perpendicular current "
          f"{np.sum(cl['p_perp'] * Vol) / Pt:.3f}, work on the rotation {P_rot / Pt:.3f}; "
          f"dissipation / int T w_s = {Pq / (Pt - P_rot):.6f}")
    dv_c = divergence(*cl["J"]); dv_o = divergence(0 * Jo, 0 * Jo, Jo)
    nrm = lambda d: np.sqrt(np.sum(np.abs(d) ** 2 * c.Vcv[1:-1, 1:-1]))
    o = cl["ops"]
    Jz_el = ((o["Nq"].T @ (o["W"] * cl["Jq"][2])) / (o["Nq"].T @ o["W"])).reshape(c.nr_v + 1, c.nz_v + 1)
    print(f"div J (central differences of the node currents): |div J_closed| / |div J_open| = {nrm(dv_c) / nrm(dv_o):.3f}; "
          f"weak residual {np.abs(cl['resid'][o['free']]).max() / np.abs(o['Ka'] @ cl['A_el']).max():.1e}; "
          f"|J_z| at the end wall / max |J_z| = {np.abs(Jz_el[:, -1]).max() / np.abs(Jz_el).max():.3f}")
    kappa, dT = closing_field(cl, s6)
    print(f"field of the closing currents (left out): inductive / electrostatic emf = {kappa:.2f}, torque change {dT:+.3f}")
    # B_w scan in the absorbed power, 50 mTorr and 5 mTorr
    powers = np.array([200, 600, 2000, 6000.0])
    scan = {}
    for p in (50.0, 5.0):
        for k in (5, "6C"):
            prev = None
            for Pin in powers:
                try:
                    prev = c.solve({**c.IDEAS[k], "P_in": Pin, "p_mTorr": p}, start=prev)
                    scan[p, k, Pin] = 1e4 * prev["B_w"] if prev["converged"] else np.nan
                    if (p, Pin) in ((50.0, 6000.0), (5.0, 600.0)):
                        print(c.summary(prev, f"idea {k}, {Pin:.0f} W, {p:.0f} mTorr"), flush=True)
                except Exception as ex:
                    print("scan failed", p, k, Pin, ex); prev = None
            print(p, k, [round(scan.get((p, k, P_), np.nan), 2) for P_ in powers], flush=True)
    figure(s5, s6, cl, Jo5, Jz_el, scan, powers, Pt, P_rot, lines)


def figure(s5, s6, cl, Jo5, Jz_el, scan, powers, Pt, P_rot, lines):
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.5), layout="constrained")
    rv, zv = 100 * c.rv, 100 * c.zv
    Zm = np.r_[-zv[:0:-1], zv]
    mir = lambda F, odd=False: np.concatenate([(-1 if odd else 1) * F[:, :0:-1], F], axis=1)
    Jmax = np.abs(Jo5).max()

    def jmap(a, Jr, Jz, Jt, title):
        k = np.unravel_index(np.argmax(np.abs(Jz)), Jz.shape)
        ph = np.exp(-1j * np.angle(Jz[k]))                  # the phase at which J_z peaks, plane theta = 0
        U, V = mir(np.real(Jr * ph), odd=True), mir(np.real(Jz * ph))
        mag = np.sqrt(np.abs(Jr) ** 2 + np.abs(Jt) ** 2 + np.abs(Jz) ** 2)
        pc = a.pcolormesh(rv, Zm, mir(mag).T / Jmax, cmap="Blues", vmin=0, vmax=1, shading="gouraud", rasterized=True)
        a.streamplot(rv, Zm, U.T, V.T, color="0.15", density=1.3, linewidth=0.6, arrowsize=0.6)
        a.add_patch(Rectangle((0, -100 * c.Zv), 100 * c.Rv, 200 * c.Zv, fill=False, lw=1.2, ec="k"))
        a.set(xlim=(0, 100 * c.Rv), ylim=(-100 * c.Zv, 100 * c.Zv), aspect="equal", xlabel="r (cm)", ylabel="z (cm)",
              title=title)
        return pc

    pc = jmap(ax[0, 0], 0 * Jo5, Jo5, 0 * Jo5, f"Idea 5 (open): J = $\\sigma$E$_z$ z, stops at the end walls\n"
              f"B$_\\omega$ = {1e4 * s5['B_w']:.2f} G, 600 W, 50 mTorr")
    jmap(ax[0, 1], cl["J"][0], cl["J"][2], cl["J"][1], f"Idea 6C (closed): div J = 0, J.n = 0 at the walls\n"
         f"B$_\\omega$ = {1e4 * s6['B_w']:.2f} G; streamlines: (J$_r$, J$_z$) at the phase of max J$_z$")
    fig.colorbar(pc, ax=ax[0, :2], shrink=0.8, label="|J$_{n=1}$| / max |J| of idea 5")

    a = ax[0, 2]
    ir = np.argmax(np.abs(Jo5[:, 0]))
    zel = 100 * cl["ops"]["nodes"][1]
    a.plot(zv, np.abs(Jo5[ir]) / Jmax, color=C_OPEN, lw=2, label="idea 5 (open)")
    a.plot(zel, np.abs(Jz_el[ir]) / Jmax, color=C_CLOSED, lw=2, label="idea 6C (closed)")
    a.axvline(100 * c.Zv, color="k", lw=1); a.text(100 * c.Zv - 0.3, 0.95, "end wall", ha="right", va="top", fontsize=8)
    a.set(xlabel="z (cm)", ylabel="|J$_z$| / max |J| of idea 5", title=f"|J$_z$| along z at r = {rv[ir]:.1f} cm (its peak)",
          ylim=(0, 1.05), xlim=(0, 100 * c.Zv + 0.5))
    a.legend(frameon=False, loc="lower left")
    o = cl["ops"]
    txt = "\n".join(lines) + (
        f"\nweak div J residual: {np.abs(cl['resid'][o['free']]).max() / np.abs(o['Ka'] @ cl['A_el']).max():.0e}"
        f"\n|J$_z$| at the end wall / max: {np.abs(Jz_el[:, -1]).max() / np.abs(Jz_el).max():.3f}")
    a.text(0.02, 0.40, txt, transform=a.transAxes, ha="left", va="top", fontsize=6.5, family="monospace")

    w5, w6 = s5["w_rmf"], s6["w_rmf"]
    p5 = s5["a"] * (w5 - s5["we"]) * w5
    p6 = cl["torque"] * w6
    vmax = max(p5.max(), p6.max())
    for a, pd, title in ((ax[1, 0], p5, f"Idea 5: absorbed RMF power density, 600 W\n(B$_\\omega$ = {1e4 * s5['B_w']:.2f} G)"),
                         (ax[1, 1], p6, f"Idea 6C: same, 600 W (B$_\\omega$ = {1e4 * s6['B_w']:.2f} G); parallel "
                          f"{np.sum(cl['p_par'] * 4 * np.pi * c.Vcv) / Pt:.0%},\nperpendicular "
                          f"{np.sum(cl['p_perp'] * 4 * np.pi * c.Vcv) / Pt:.0%}, rotation {P_rot / Pt:.0%}")):
        pc2 = a.pcolormesh(rv, Zm, mir(pd).T / 1e3, cmap="Oranges", vmin=0, vmax=vmax / 1e3, shading="gouraud",
                           rasterized=True)
        a.add_patch(Rectangle((0, -100 * c.Zv), 100 * c.Rv, 200 * c.Zv, fill=False, lw=1.2, ec="k"))
        a.set(xlim=(0, 100 * c.Rv), ylim=(-100 * c.Zv, 100 * c.Zv), aspect="equal", xlabel="r (cm)", ylabel="z (cm)",
              title=title)
    fig.colorbar(pc2, ax=ax[1, :2], shrink=0.8, label="torque x $\\omega$ (kW/m$^3$)")

    a = ax[1, 2]
    for p, ls in ((50.0, "-"), (5.0, "--")):
        for k, col in ((5, C_OPEN), ("6C", C_CLOSED)):
            a.plot(powers, [scan.get((p, k, P_), np.nan) for P_ in powers], ls=ls, color=col, lw=2, marker="o", ms=4,
                   label=f"{'idea 5 (open)' if k == 5 else 'idea 6C (closed)'}, {p:.0f} mTorr")
    a.axhline(B_ANT, color=C_REF, ls=":", lw=1.2); a.text(210, B_ANT * 1.04, f"antenna {B_ANT:.2f} G", color="0.3", fontsize=8)
    a.axvline(600, color=C_REF, lw=0.8)
    a.set(xscale="log", yscale="log", xlabel="absorbed RMF power P$_{in}$ (W)", ylabel="B$_\\omega$ needed (G, vacuum)",
          title="RMF amplitude that delivers P$_{in}$")
    a.set_xticks(powers, [f"{P_:.0f}" for P_ in powers]); a.set_xticks([], minor=True)
    yt = [1, 1.5, 2, 3, 4, 6]
    a.set_yticks(yt, [f"{y:g}" for y in yt]); a.set_yticks([], minor=True)
    a.grid(alpha=0.3); a.legend(frameon=False, fontsize=7.5)
    fig.suptitle("v3 idea 6C: finite-length closure of the RMF-driven n = 1 current (Ar 50 mTorr, B$_0$ = 17.9 G)", fontsize=11)
    out = c.HERE / "v3_idea6C_closure_check.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
