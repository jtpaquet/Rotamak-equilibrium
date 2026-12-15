"""Plots shared by the five v3 ideas: page 1 as in v1/v2 (vacuum, final state, v2, cuts, convergence),
page 2 with the particle and force balance, then any idea-specific page."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
import v3_core as c

C_VAC, C_V2, C_PREV, C_NEW = "0.45", "#c2410c", "#15803d", "#1f4e79"
X, Zf = 100 * np.r_[-c.r[:0:-1], c.r], 100 * np.r_[-c.z[:0:-1], c.z]
iO8 = round(0.08 / c.h)                                          # axial cut at r = 8 cm, as in v1/v2
OPEN_LEVELS = np.linspace(0, c.psi_ext[-1, 0], 25)[1:]
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5})


def full(F):
    F = np.concatenate([F[:, :0:-1], F], axis=1)
    return np.concatenate([F[:0:-1, :], F], axis=0)


def on_grid(Fv, fill=np.nan):
    F = np.full((c.Nr, c.Nz), fill, dtype=float); F[:c.nr_v, :c.nz_v] = Fv
    return F


def frame(ax, coils=True):
    ax.add_patch(Rectangle((-100 * c.Rv, -100 * c.Zv), 200 * c.Rv, 200 * c.Zv, fill=False, lw=1.0, ec="k"))
    if coils:
        for sx in (-1, 1):
            for sz in (-1, 1):
                ax.add_patch(Rectangle((100 * (c.R_in_c if sx > 0 else -c.R_out_c), 100 * (c.z_lo_c if sz > 0 else -c.z_hi_c)),
                                       100 * (c.R_out_c - c.R_in_c), 100 * (c.z_hi_c - c.z_lo_c), color="#b45309", zorder=5))
    ax.plot([0], [100 * c.z_sensor], marker="v", color="m", ms=5, zorder=6)
    ax.set_aspect("equal")


def flux_map(ax, psi, n, title, nmax=None):
    pc = None
    if n is not None and n.max() > 0:
        nn = n / n.max()
        inside = full(np.where(c.ves, 1, 0)).T > 0
        pc = ax.pcolormesh(X, Zf, np.ma.masked_where(~inside, full(nn).T), cmap="Blues", shading="gouraud", vmin=0, vmax=1,
                           rasterized=True)
    lev = OPEN_LEVELS
    if psi[c.cell].min() < 0:
        lev = np.r_[np.linspace(psi[c.cell].min(), 0, 7)[1:-1], lev]
    ax.contour(X, Zf, full(psi).T, levels=np.sort(lev), colors="0.3", linewidths=0.45, linestyles="solid")
    if psi[c.cell].min() < 0:
        ps = psi.copy(); ps[0] = psi[1]
        ax.contour(X, Zf, full(ps).T, levels=[0], colors="#dc2626", linewidths=1.5)
    frame(ax)
    ax.set(title=title, xlabel="r (cm)")
    return pc


def cut_z(F):
    return np.r_[F[iO8, :0:-1], F[iO8]]


def page1(pdf, st, v2, title, prev=None, prev_label="previous idea", label="this idea"):
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=[2.6, 1, 1], width_ratios=[1, 1, 1, 0.95])
    states = [("Vacuum (coils only)", st["psi_vac"], None, None, dict(ls="--", color=C_VAC))]
    states.append((f"{label}\nI$_p$ = {st['Ip']:.0f} A, n$_{{max}}$ = {st['n_O']:.2g} m$^{{-3}}$", st["psi"], st["n"], st,
                   dict(ls="-", color=C_NEW, lw=1.6)))
    states.append((f"v2 (repository)\nI$_p$ = {v2['Ip']:.0f} A, n$_{{max}}$ = {v2['n_O']:.2g} m$^{{-3}}$", v2["psi"], v2["n"], v2,
                   dict(ls="-", color=C_V2)))
    for k, (t, ps, n, _, _) in enumerate(states):
        ax = fig.add_subplot(gs[0, k])
        pc_ = flux_map(ax, ps, n, t)
        ax.axvline(100 * c.r[iO8], color="0.5", ls=":", lw=0.8)
        if k == 0:
            ax.set_ylabel("z (cm)")
        if pc_ is not None:
            pc = pc_
    fig.colorbar(pc, ax=fig.axes[1:3], label="n / n$_{max}$ (each panel)", shrink=0.8)

    # cuts
    lines = [(st["psi_vac"], None, "vacuum", dict(ls="--", color=C_VAC))]
    lines.append((v2["psi"], v2, "v2", dict(ls="-", color=C_V2)))
    if prev is not None:
        lines.append((prev["psi"], prev, prev_label, dict(ls="-.", color=C_PREV)))
    lines.append((st["psi"], st, label, dict(ls="-", color=C_NEW, lw=1.6)))
    zfull = 100 * np.r_[-c.z[:0:-1], c.z]
    for col, (lab, key, scale) in enumerate(((r"n (m$^{-3}$)", "n", 1), (r"B$_z$ (G)", "Bz", 1e4), (r"J$_\theta$ (kA/m$^2$)", "Jt", 1e-3))):
        axr, axz = fig.add_subplot(gs[1, col]), fig.add_subplot(gs[2, col])
        for ps, s, name, sty in lines:
            if s is None:
                if key == "Bz":
                    Bz = np.gradient(ps, c.h, axis=0) / np.where(c.R > 0, c.R, 1); Bz[0] = 2 * ps[1] / c.h**2
                    axr.plot(100 * c.r, scale * Bz[:, 0], label=name, **sty); axz.plot(zfull, scale * cut_z(Bz), **sty)
                elif key != "n":
                    axr.plot(100 * c.r, 0 * c.r, label=name, **sty); axz.plot(zfull, 0 * zfull, **sty)
                continue
            F = s[key]
            if key == "n":
                axr.semilogy(100 * c.r[:c.nr_v], F[:c.nr_v, 0], label=name, **sty)
                axz.semilogy(zfull, np.where(cut_z(F) > 0, cut_z(F), np.nan), **sty)
            else:
                axr.plot(100 * c.r, scale * F[:, 0], label=name, **sty); axz.plot(zfull, scale * cut_z(F), **sty)
        for a in (axr, axz):
            a.set_ylabel(lab)
            if key != "n":
                a.axhline(0, color="0.75", lw=0.7)
        if key == "n":
            top = max(s["n"].max() for _, s, _, _ in lines if s is not None)
            for a in (axr, axz):
                a.set_ylim(top * 3e-3, top * 2)
        axr.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
        axz.axvline(-100 * c.Zv, color="k", ls=":", lw=0.8); axz.axvline(100 * c.Zv, color="k", ls=":", lw=0.8)
        axr.set_xlabel("r (cm), midplane z = 0"); axz.set_xlabel(f"z (cm), at r = {100 * c.r[iO8]:.0f} cm")
        if col == 1:
            axr.legend(frameon=False, fontsize=7.5)

    # convergence
    hs = st["hist"]
    ax = fig.add_subplot(gs[0, 3])
    it = np.arange(1, len(hs["err"]) + 1)
    ax.semilogy(it, hs["err"], color="k", label=r"max|$\Delta\psi$|/max|$\psi$|")
    ax.set(xlabel="Picard iteration", title="Convergence")
    ax.grid(alpha=0.3, which="both")
    ax2 = fig.add_subplot(gs[1:, 3])
    for key, lab, col_ in (("Te", "T$_e$", "#7c3aed"), ("B_w", r"B$_\omega$", "#0891b2"), ("we_max", r"max $\omega_e/\omega$", "#16a34a"),
                           ("n_O", r"n$_{max}$", "#ca8a04"), ("Ip", "|I$_p$|", "#dc2626")):
        v = np.abs(np.array(hs[key]))
        ax2.plot(it, v / v[-1], label=lab, color=col_)
    ax2.set(xlabel="Picard iteration", ylabel="value / final value", title="Iteration history", ylim=(0, 3))
    ax2.legend(frameon=False, fontsize=7.5); ax2.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    pdf.savefig(fig); plt.close(fig)


def table(ax, rows, cols, lw=0.52):
    ax.axis("off")
    k = len(cols) - 1
    tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="right", colLoc="right",
                  colWidths=[lw] + [(1 - lw) / k] * k, bbox=[-0.12, 0.0, 1.24, 1.0])
    tb.auto_set_font_size(False); tb.set_fontsize(6.8)
    for (i, j), cl in tb.get_celld().items():
        cl.set_linewidth(0.3)
        if j == 0:
            cl.set_text_props(ha="left"); cl._loc = "left"


def fmt_rows(states, v2=None):
    """Scalars of each state as table rows (column per state)."""
    def g(s, k, f):
        if s is None or k not in s or s[k] is None:
            return "-"
        v = s[k]
        return f(v) if not (isinstance(v, float) and np.isnan(v)) else "none"
    keys = [("Te (eV)", "Te", lambda v: f"{v:.2f}"), ("n_max (m^-3)", "n_O", lambda v: f"{v:.2e}"),
            ("B_w, vacuum (G)", "B_w", lambda v: f"{1e4 * v:.2f}"),
            ("w_e/w (min-max)", "we", lambda v: (f"{np.min(v) / 1.5664e6:.2g}-{np.max(v) / 1.5664e6:.2g}" if np.ptp(v) > 1e-3 * np.max(v)
                                               else f"{np.max(v) / 1.5664e6:.3g}") if np.ndim(v) else f"{v / 1.5664e6:.3g}"),
            ("Ip (A)", "Ip", lambda v: f"{v:.0f}"), ("Rs (cm)", "Rs", lambda v: f"{100 * v:.1f}"),
            ("Phi_trap (uWb)", "Phi", lambda v: f"{1e6 * v:.1f}"), ("Bz(0,0) (G)", "Bz0", lambda v: f"{v:.1f}"),
            ("dBz at sensor (G)", "dBz_sensor", lambda v: f"{v:+.1f}"),
            ("P lost by ionisation (W)", "P_loss", lambda v: f"{v:.3g}"), ("P absorbed RMF (W)", "P_rmf", lambda v: f"{v:.3g}"),
            ("tau_p (ms)", "tau_p", lambda v: f"{1e3 * v:.2f}"), ("E_T per ion (eV)", "E_T", lambda v: f"{v:.0f}"),
            ("D ambipolar (m^2/s)", "D", lambda v: f"{v:.2f}"), ("share of grad p on neutrals", "drag_frac", lambda v: f"{v:.2f}"),
            ("wall loss: ends / total", "wall_split", lambda v: f"{v:.2f}")]
    return [[lab] + [g(s, k, f) for s in states] for lab, k, f in keys]


def smooth_map(ax, Fv, cmap, vmin, vmax):
    """Vessel-node field on the full cross-section, smooth shading, rasterised (no cell seams in the PDF)."""
    F = np.ma.masked_invalid(full(on_grid(Fv)).T)
    return ax.pcolormesh(X, Zf, F, cmap=cmap, shading="gouraud", vmin=vmin, vmax=vmax, rasterized=True)


def page2(pdf, st, v2, title, prev=None, prev_label="previous idea", label="this idea"):
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1])
    T = st["Te"] + st["P"]["Ti_eV"]
    # (0,0) particle flux on the density
    ax = fig.add_subplot(gs[0, 0])
    n = st["n"]
    inside = full(np.where(c.ves, 1, 0)).T > 0
    pc = ax.pcolormesh(X, Zf, np.ma.masked_where(~inside, full(n / n.max()).T), cmap="Blues", shading="gouraud", vmin=0, vmax=1,
                       rasterized=True)
    Gr, Gz = st["Gamma"]
    sk = 3
    RR, ZZ = c.Rvn[::sk, ::sk], c.Zvn[::sk, ::sk]
    for sz in (1, -1):
        ax.quiver(100 * RR, sz * 100 * ZZ, Gr[::sk, ::sk], sz * Gz[::sk, ::sk], color="#b91c1c", scale=None, width=0.004)
    ps = st["psi"].copy(); ps[0] = ps[1]
    ax.contour(X, Zf, full(st["psi"]).T, levels=OPEN_LEVELS[::2], colors="0.4", linewidths=0.4)
    frame(ax)
    ax.set(title=f"Particle flux $\\Gamma$ (arrows, right half) on n/n$_{{max}}$\nends {100 * st['wall_split']:.0f}%, side wall "
                 f"{100 * (1 - st['wall_split']):.0f}% of the loss", xlabel="r (cm)", ylabel="z (cm)")
    fig.colorbar(pc, ax=ax, shrink=0.7, label="n / n$_{max}$")
    # (0,1) drag share
    ax = fig.add_subplot(gs[0, 1])
    pc = smooth_map(ax, np.clip(st["drag_map"], 0, 1.5), "magma_r", 0, 1.5)
    ax.contour(X, Zf, full(st["psi"]).T, levels=OPEN_LEVELS[::2], colors="0.6", linewidths=0.4)
    frame(ax)
    ax.set(title=f"|J$\\times$B $-$ $\\nabla$p| / |$\\nabla$p|: share of $\\nabla$p held by the neutrals\n"
                 f"(0: GS force balance, 1: no magnetic confinement). Volume mean {st['drag_frac']:.2f}", xlabel="r (cm)")
    fig.colorbar(pc, ax=ax, shrink=0.7)
    # (0,2) omega_e map
    ax = fig.add_subplot(gs[0, 2])
    wm = st["we"] / st["w_rmf"]
    pc = smooth_map(ax, wm, "viridis", wm.min() * (0.95 if np.ptp(wm) == 0 else 1), wm.max() * (1.05 if np.ptp(wm) == 0 else 1))
    ax.contour(X, Zf, full(st["psi"]).T, levels=OPEN_LEVELS[::2], colors="w", linewidths=0.4)
    frame(ax)
    ax.set(title=r"$\omega_e/\omega_{RMF}$" + f"\n{st['P']['omega']} ({'one value' if st['P']['omega'] == 'const' else 'flux function'})",
           xlabel="r (cm)")
    fig.colorbar(pc, ax=ax, shrink=0.7)
    # (0,3) local RMF amplitude
    ax = fig.add_subplot(gs[0, 3])
    Bl = np.sqrt(st["A2"]) / np.where(c.Rvn > 0, c.Rvn, np.nan) / st["B_w"]
    Bl[0] = Bl[1]
    pc = smooth_map(ax, Bl, "cividis", 0, max(1.0, np.nanmax(Bl)))
    frame(ax)
    ax.set(title=f"Local RMF amplitude |A$_z$|/(r B$_\\omega$)\nB$_\\omega$ (vacuum) = {1e4 * st['B_w']:.2f} G, rmf = {st['P']['rmf']}",
           xlabel="r (cm)")
    fig.colorbar(pc, ax=ax, shrink=0.7)
    # (1,0) omega_e(psi)
    ax = fig.add_subplot(gs[1, 0])
    for s, lab, col, ls in ((v2, "v2", C_V2, "-"), (prev, prev_label, C_PREV, "-."), (st, label, C_NEW, "-")):
        if s is None:
            continue
        if "pc" in s:
            ax.plot(1e6 * s["pc"], s["wc"] / s["w_rmf"], color=col, ls=ls, lw=1.5, label=lab, marker="." if len(s["pc"]) > 2 else None, ms=3)
        else:
            pv = s["psi"][c.ves]
            ax.plot(1e6 * np.array([pv.min(), pv.max()]), [s["we"] / s["w_rmf"]] * 2, color=col, ls=ls, label=lab)
    ax.axvline(0, color="0.7", lw=0.7)
    ax.set(xlabel=r"$\psi$ ($\mu$Wb/rad)", ylabel=r"$\omega_e/\omega_{RMF}$", title=r"Electron rotation on each flux surface", yscale="log")
    ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3, which="both")
    # (1,1) radial force balance at the midplane
    ax = fig.add_subplot(gs[1, 1])
    fm = st["force_mid"]
    rr = 100 * c.rv
    ax.plot(rr, fm["JxB"], color="#2563eb", label=r"(J$\times$B)$_r$")
    ax.plot(rr, fm["gradp"], color="#dc2626", label=r"$\partial_r$p")
    ax.plot(rr, fm["JxB"] - fm["gradp"], color="k", ls="--", label=r"difference = neutral drag on the ions")
    ax.axhline(0, color="0.7", lw=0.7)
    ax.set(xlabel="r (cm), midplane", ylabel="N/m$^3$", title="Radial force balance at the midplane")
    ax.legend(frameon=False, fontsize=7.5)
    # (1,2) collision frequencies and gamma
    ax = fig.add_subplot(gs[1, 2])
    nu_ei = st["nu_ei"][:, 0]
    ax.semilogy(rr, np.full_like(rr, st["nu_en"]), color="#0891b2", label=r"$\nu_{en}$")
    ax.semilogy(rr, nu_ei, color="#7c3aed", label=r"$\nu_{ei}$")
    Bl_mid = np.sqrt(st["A2"][:, 0]) / np.where(c.rv > 0, c.rv, np.nan)
    gam = c.e * Bl_mid / (c.me * (st["nu_en"] + nu_ei))
    ax.set(xlabel="r (cm), midplane", ylabel="1/s", title="Electron collisions and Milroy's $\\gamma$ (local B$_\\omega$)")
    ax.grid(alpha=0.3, which="both")
    axg = ax.twinx()
    axg.semilogy(rr, gam, color="#16a34a", label=r"$\gamma$ = eB$_\omega$/(m$_e\nu_e$), right axis")
    axg.set_ylabel(r"$\gamma$", color="#16a34a")
    hs_, ls_ = ax.get_legend_handles_labels(); hg, lg = axg.get_legend_handles_labels()
    ax.legend(hs_ + hg, ls_ + lg, frameon=False, fontsize=7.5)
    # (1,3) table
    ax = fig.add_subplot(gs[1, 3])
    states, cols = [st], ["", label]
    if prev is not None:
        states.append(prev); cols.append(prev_label)
    states.append(v2); cols.append("v2")
    table(ax, fmt_rows(states), cols)
    fig.suptitle(title + " | particle and force balance", fontsize=10)
    pdf.savefig(fig); plt.close(fig)


def text_page(pdf, title, text):
    fig = plt.figure(figsize=(14, 8.5))
    fig.text(0.04, 0.95, title, fontsize=13, weight="bold", va="top")
    fig.text(0.04, 0.90, text, fontsize=9.5, va="top", family="monospace", wrap=True)
    pdf.savefig(fig); plt.close(fig)
