"""Plots shared by the v3 ideas: page 1 as in v1/v2 (vacuum, final state, v2, cuts, convergence), page 2 with the
particle and force balance, small helpers for the idea-specific pages, and the boilerplate of the idea scripts."""
import contextlib
from pathlib import Path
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


# ---------------------------------------------------------------- idea scripts
def solve_idea(k):
    """v2 from the repository, then ideas k - 1 (None for k = 1) and k, with their summaries printed."""
    v2 = c.load_v2()
    prev = c.solve(c.IDEAS[k - 1]) if k > 1 else None
    st = c.solve(c.IDEAS[k])
    for s, name in ((prev, f"idea {k - 1}"), (st, f"idea {k}")):
        if s is not None:
            print(c.summary(s, name))
    return v2, prev, st


@contextlib.contextmanager
def idea_pdf(script, k, text, title, st, v2, prev=None):
    """PDF next to the script: text page, page 1 and page 2; the script adds its own pages inside the `with`."""
    out = Path(script).with_suffix(".pdf")
    with PdfPages(out) as pdf:
        text_page(pdf, f"v3 idea {k}", text)
        page1(pdf, st, v2, title, prev, prev_label=f"idea {k - 1}", label=f"idea {k}")
        page2(pdf, st, v2, f"v3 idea {k}", prev, prev_label=f"idea {k - 1}", label=f"idea {k}")
        yield pdf
    print("saved", out)


def new_page(rows, cols, **gridspec):
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    return fig, fig.add_gridspec(rows, cols, **gridspec)


def save_page(pdf, fig, title, fontsize=10):
    fig.suptitle(title, fontsize=fontsize)
    pdf.savefig(fig); plt.close(fig)


def header(fig, title, lines, top=0.855):
    """Page title, then one line each for the idea, how it is done and the result, above the panels (v3_overview)."""
    if fig.get_layout_engine() is not None:
        fig.get_layout_engine().set(rect=(0, 0, 1, top))
    fig.text(0.012, 0.985, title, fontsize=14, weight="bold", va="top")
    for j, (lab, txt) in enumerate(zip(("Idea", "How", "Result"), lines)):
        fig.text(0.012, 0.945 - 0.031 * j, lab, fontsize=10.5, weight="bold", va="top", color=C_NEW)
        fig.text(0.07, 0.945 - 0.031 * j, txt, fontsize=10.5, va="top")


def finish(pdf, fig, title, head=None, fontsize=10):
    """save_page, or with head = (title, (idea, how, result)) the page of v3_overview."""
    if head:
        header(fig, *head)
        pdf.savefig(fig); plt.close(fig)
    else:
        save_page(pdf, fig, title, fontsize)


def text_page(pdf, title, text):
    fig = plt.figure(figsize=(14, 8.5))
    fig.text(0.04, 0.95, title, fontsize=13, weight="bold", va="top")
    fig.text(0.04, 0.90, text, fontsize=9.5, va="top", family="monospace", wrap=True)
    pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------- building blocks
def full(F):
    """Half-domain field (r >= 0, z >= 0) -> full cross-section (x = +-r, z = +-z)."""
    F = np.concatenate([F[:, :0:-1], F], axis=1)
    return np.concatenate([F[:0:-1, :], F], axis=0)


def cut_z(F):
    """Axial cut at r = 8 cm, both halves."""
    return np.r_[F[iO8, :0:-1], F[iO8]]


def frame(ax):
    """Vessel, bias coils and Hall sensor."""
    ax.add_patch(Rectangle((-100 * c.Rv, -100 * c.Zv), 200 * c.Rv, 200 * c.Zv, fill=False, lw=1.0, ec="k"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            ax.add_patch(Rectangle((100 * (c.R_in_c if sx > 0 else -c.R_out_c), 100 * (c.z_lo_c if sz > 0 else -c.z_hi_c)),
                                   100 * (c.R_out_c - c.R_in_c), 100 * (c.z_hi_c - c.z_lo_c), color="#b45309", zorder=5))
    ax.plot([0], [100 * c.z_sensor], marker="v", color="m", ms=5, zorder=6)
    ax.set_aspect("equal")


def smooth_map(ax, Fv, cmap, vmin, vmax):
    """Vessel-node field on the full cross-section, smooth shading, rasterised (no cell seams in the PDF)."""
    F = np.ma.masked_invalid(full(c.on_grid(Fv, np.nan)).T)
    return ax.pcolormesh(X, Zf, F, cmap=cmap, shading="gouraud", vmin=vmin, vmax=vmax, rasterized=True)


def field_map(ax, Fv, cmap, vmin, vmax, title, psi=None, color="0.4", cbar=None):
    """smooth_map with the flux surfaces of psi, the vessel and coils, a title and a colour bar."""
    pc = smooth_map(ax, Fv, cmap, vmin, vmax)
    if psi is not None:
        ax.contour(X, Zf, full(psi).T, levels=OPEN_LEVELS[::2], colors=color, linewidths=0.4)
    frame(ax)
    ax.set(title=title, xlabel="r (cm)")
    ax.figure.colorbar(pc, ax=ax, **(cbar or dict(shrink=0.7)))
    return pc


def flux_map(ax, psi, n, title):
    """Flux surfaces (separatrix in red) on n / n_max."""
    pc = None
    if n is not None and n.max() > 0:
        pc = smooth_map(ax, n[:c.nr_v, :c.nz_v] / n.max(), "Blues", 0, 1)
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


def flux_maps(fig, gs, panels, shrink):
    """One flux_map per (title, psi, n) along the first row of gs, with one colour bar for the density panels."""
    axes, pcs = [], []
    for j, (title, psi, n) in enumerate(panels):
        axes.append(fig.add_subplot(gs[0, j]))
        pcs.append(flux_map(axes[-1], psi, n, title))
    axes[0].set_ylabel("z (cm)")
    fig.colorbar([p for p in pcs if p is not None][-1], ax=axes[1:], label="n / n$_{max}$ (each panel)", shrink=shrink)
    return axes


def vacuum(st):
    """The coils-only state, for the cuts."""
    return dict(psi=st["psi_vac"], Bz=c.bz(st["psi_vac"]), Jt=np.zeros_like(st["psi_vac"]))


def compared(st, v2, prev=None, label="this idea", prev_label="previous idea"):
    """(state, label, line style) of v2, the previous idea and this idea."""
    lines = [(v2, "v2", dict(color=C_V2))]
    if prev is not None:
        lines.append((prev, prev_label, dict(ls="-.", color=C_PREV)))
    return lines + [(st, label, dict(color=C_NEW, lw=1.6))]


MIDPLANE = {"n": ("n (m$^{-3}$)", 1, "Density, midplane"), "Bz": ("B$_z$ (G)", 1e4, "Axial field, midplane"),
            "Jt": ("J$_\\theta$ (kA/m$^2$)", 1e-3, "Current density, midplane")}


def midplane(ax, lines, key, **kw):
    """Midplane cut of n, Bz or Jt for each (state, label, line style)."""
    ylabel, scale, title = MIDPLANE[key]
    for s, label, sty in lines:
        if key == "n":
            ax.semilogy(100 * c.rv, s["n"][:c.nr_v, 0], label=label, **sty)
        else:
            ax.plot(100 * c.r, scale * s[key][:, 0], label=label, **sty)
    ax.set(xlabel="r (cm), midplane", ylabel=ylabel, title=title, **kw)


def rotation_profile(ax, lines, title="Electron rotation profile"):
    """omega_e / omega against the volume-equivalent radius of the flux surface (a line for a single omega_e)."""
    for s, label, sty in lines:
        if np.ndim(s["we"]) == 0:
            ax.axhline(s["we"] / s["w_rmf"], label=label, **sty)
        else:
            ax.plot(100 * c.r_vol(s["psi"], s["pc"]), s["wc"] / s["w_rmf"], label=label, **sty)
    ax.set(xlabel="volume-equivalent radius of the flux surface (cm)", ylabel="$\\omega_e/\\omega_{RMF}$",
           title=title, yscale="log")
    ax.grid(alpha=0.3, which="both")


def rmf_ratio(st):
    """Local RMF amplitude |A_z| / r over the vacuum B_w, on the vessel nodes (axis: next node)."""
    Bl = np.sqrt(st["A2"]) / np.where(c.Rvn > 0, c.Rvn, np.nan) / st["B_w"]
    Bl[0] = Bl[1]
    return Bl


# ---------------------------------------------------------------- tables
TABLE = [("Te (eV)", "Te", 1, ".2f"), ("n_max (m^-3)", "n_O", 1, ".2e"), ("B_w, vacuum (G)", "B_w", 1e4, ".2f"),
         ("w_e/w (min-max)", "we", None, None), ("Ip (A)", "Ip", 1, ".0f"), ("Rs (cm)", "Rs", 100, ".1f"),
         ("Phi_trap (uWb)", "Phi", 1e6, ".1f"), ("Bz(0,0) (G)", "Bz0", 1, ".1f"), ("dBz at sensor (G)", "dBz_sensor", 1, "+.1f"),
         ("P lost by ionisation (W)", "P_loss", 1, ".3g"), ("P absorbed RMF (W)", "P_rmf", 1, ".3g"),
         ("tau_p (ms)", "tau_p", 1e3, ".2f"), ("E_T per ion (eV)", "E_T", 1, ".0f"), ("D ambipolar (m^2/s)", "D", 1, ".2f"),
         ("share of grad p on neutrals", "drag_frac", 1, ".2f"), ("wall loss: ends / total", "wall_split", 1, ".2f")]


def fmt_value(s, key, scale, fmt):
    if key not in s:
        return "-"
    if key == "we":
        w = np.asarray(s["we"]) / s["w_rmf"]
        return f"{w.min():.2g}-{w.max():.2g}" if np.ptp(w) > 1e-3 * w.max() else f"{w.max():.3g}"
    v = scale * np.asarray(s[key])
    if v.size > 1:                                   # a field (D with Te(psi), idea 6): its range
        return f"{format(np.nanmin(v), fmt)}-{format(np.nanmax(v), fmt)}"
    return "none" if np.isnan(v) else format(v, fmt)


def state_table(ax, lines, keep=None, lw=0.52):
    """Key numbers of each (state, label), one column per state; keep: row labels to keep (prefixes)."""
    rows = [[lab] + [fmt_value(s, key, scale, fmt) for s, _, _ in lines] for lab, key, scale, fmt in TABLE
            if keep is None or lab.startswith(keep)]
    cols = [""] + [label for _, label, _ in lines]
    table(ax, rows, cols, lw)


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


# ---------------------------------------------------------------- page 1: equilibrium, cuts, convergence
def page1(pdf, st, v2, title, prev=None, prev_label="previous idea", label="this idea", hist_label="Picard iteration"):
    fig, gs = new_page(3, 4, height_ratios=[2.6, 1, 1], width_ratios=[1, 1, 1, 0.95])
    axes = flux_maps(fig, gs, [
        ("Vacuum (coils only)", st["psi_vac"], None),
        (f"{label}\nI$_p$ = {st['Ip']:.0f} A, n$_{{max}}$ = {st['n_O']:.2g} m$^{{-3}}$", st["psi"], st["n"]),
        (f"v2 (repository)\nI$_p$ = {v2['Ip']:.0f} A, n$_{{max}}$ = {v2['n_O']:.2g} m$^{{-3}}$", v2["psi"], v2["n"])], 0.8)
    for ax in axes:
        ax.axvline(100 * c.r[iO8], color="0.5", ls=":", lw=0.8)

    # cuts at the midplane and at r = 8 cm
    lines = [(vacuum(st), "vacuum", dict(ls="--", color=C_VAC))] + compared(st, v2, prev, label, prev_label)
    for col, key in enumerate(("n", "Bz", "Jt")):
        ylabel, scale, _ = MIDPLANE[key]
        axr, axz = fig.add_subplot(gs[1, col]), fig.add_subplot(gs[2, col])
        for s, name, sty in lines:
            if key not in s:                                     # no density in vacuum
                continue
            F = scale * s[key]
            if key == "n":
                axr.semilogy(100 * c.rv, F[:c.nr_v, 0], label=name, **sty)
                axz.semilogy(Zf, np.where(cut_z(F) > 0, cut_z(F), np.nan), **sty)
            else:
                axr.plot(100 * c.r, F[:, 0], label=name, **sty)
                axz.plot(Zf, cut_z(F), **sty)
        for a in (axr, axz):
            a.set_ylabel(ylabel)
            if key == "n":
                top = max(s["n"].max() for s, _, _ in lines if "n" in s)
                a.set_ylim(top * 3e-3, top * 2)
            else:
                a.axhline(0, color="0.75", lw=0.7)
        axr.axvline(100 * c.Rv, color="k", ls=":", lw=0.8)
        axz.axvline(-100 * c.Zv, color="k", ls=":", lw=0.8); axz.axvline(100 * c.Zv, color="k", ls=":", lw=0.8)
        axr.set_xlabel("r (cm), midplane z = 0"); axz.set_xlabel(f"z (cm), at r = {100 * c.r[iO8]:.0f} cm")
        if key == "Bz":
            axr.legend(frameon=False, fontsize=7.5)

    # convergence
    hs = st["hist"]
    it = np.arange(1, len(hs["err"]) + 1)
    ax = fig.add_subplot(gs[0, 3])
    ax.semilogy(it, hs["err"], color="k", label=r"max|$\Delta\psi$|/max|$\psi$|")
    ax.set(xlabel=hist_label, title="Convergence")
    ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs[1:, 3])
    for key, lab, col in (("Te", "T$_e$", "#7c3aed"), ("B_w", r"B$_\omega$", "#0891b2"), ("we_max", r"max $\omega_e/\omega$", "#16a34a"),
                          ("n_O", r"n$_{max}$", "#ca8a04"), ("Ip", "|I$_p$|", "#dc2626")):
        v = np.abs(np.array(hs[key]))
        ax.plot(it, v / v[-1], label=lab, color=col)
    ax.set(xlabel=hist_label, ylabel="value / final value", title="Iteration history", ylim=(0, 3))
    ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3)
    save_page(pdf, fig, title)


# ---------------------------------------------------------------- page 2: particle and force balance
def page2(pdf, st, v2, title, prev=None, prev_label="previous idea", label="this idea"):
    fig, gs = new_page(2, 4, height_ratios=[1.35, 1])
    # particle flux on the density
    ax = fig.add_subplot(gs[0, 0])
    field_map(ax, st["n"][:c.nr_v, :c.nz_v] / st["n"].max(), "Blues", 0, 1,
              f"Particle flux $\\Gamma$ (arrows, right half) on n/n$_{{max}}$\nends {100 * st['wall_split']:.0f}%, side wall "
              f"{100 * (1 - st['wall_split']):.0f}% of the loss", psi=st["psi"], cbar=dict(shrink=0.7, label="n / n$_{max}$"))
    Gr, Gz = st["Gamma"]
    sk = 3
    for sz in (1, -1):
        ax.quiver(100 * c.Rvn[::sk, ::sk], sz * 100 * c.Zvn[::sk, ::sk], Gr[::sk, ::sk], sz * Gz[::sk, ::sk],
                  color="#b91c1c", scale=None, width=0.004)
    ax.set_ylabel("z (cm)")
    # share of grad p held by the neutrals
    field_map(fig.add_subplot(gs[0, 1]), np.clip(st["drag_map"], 0, 1.5), "magma_r", 0, 1.5,
              f"|J$\\times$B $-$ $\\nabla$p| / |$\\nabla$p|: share of $\\nabla$p held by the neutrals\n"
              f"(0: GS force balance, 1: no magnetic confinement). Volume mean {st['drag_frac']:.2f}", psi=st["psi"], color="0.6")
    # omega_e map (range widened when omega_e is a single value)
    wm = st["we"] / st["w_rmf"]
    pad = 0.05 if np.ptp(wm) == 0 else 0.0
    field_map(fig.add_subplot(gs[0, 2]), wm, "viridis", wm.min() * (1 - pad), wm.max() * (1 + pad),
              r"$\omega_e/\omega_{RMF}$" + f"\n{st['P']['omega']} ({'one value' if st['P']['omega'] == 'const' else 'flux function'})",
              psi=st["psi"], color="w")
    # local RMF amplitude
    Bl = rmf_ratio(st)
    field_map(fig.add_subplot(gs[0, 3]), Bl, "cividis", 0, max(1.0, np.nanmax(Bl)),
              f"Local RMF amplitude |A$_z$|/(r B$_\\omega$)\nB$_\\omega$ (vacuum) = {1e4 * st['B_w']:.2f} G, rmf = {st['P']['rmf']}")

    lines = compared(st, v2, prev, label, prev_label)
    # omega_e(psi)
    ax = fig.add_subplot(gs[1, 0])
    for s, lab, sty in lines:
        if "pc" in s:
            ax.plot(1e6 * s["pc"], s["wc"] / s["w_rmf"], label=lab, marker="." if len(s["pc"]) > 2 else None, ms=3, **sty)
        else:
            pv = s["psi"][c.ves]
            ax.plot(1e6 * np.array([pv.min(), pv.max()]), [s["we"] / s["w_rmf"]] * 2, label=lab, **sty)
    ax.axvline(0, color="0.7", lw=0.7)
    ax.set(xlabel=r"$\psi$ ($\mu$Wb/rad)", ylabel=r"$\omega_e/\omega_{RMF}$", title=r"Electron rotation on each flux surface", yscale="log")
    ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.3, which="both")
    # radial force balance at the midplane
    ax = fig.add_subplot(gs[1, 1])
    fm, rr = st["force_mid"], 100 * c.rv
    ax.plot(rr, fm["JxB"], color="#2563eb", label=r"(J$\times$B)$_r$")
    ax.plot(rr, fm["gradp"], color="#dc2626", label=r"$\partial_r$p")
    ax.plot(rr, fm["JxB"] - fm["gradp"], color="k", ls="--", label=r"difference = neutral drag on the ions")
    ax.axhline(0, color="0.7", lw=0.7)
    ax.set(xlabel="r (cm), midplane", ylabel="N/m$^3$", title="Radial force balance at the midplane")
    ax.legend(frameon=False, fontsize=7.5)
    # collision frequencies and Milroy's gamma with the local RMF amplitude
    ax = fig.add_subplot(gs[1, 2])
    nu_ei = st["nu_ei"][:, 0]
    ax.semilogy(rr, np.full_like(rr, st["nu_en"]), color="#0891b2", label=r"$\nu_{en}$")
    ax.semilogy(rr, nu_ei, color="#7c3aed", label=r"$\nu_{ei}$")
    ax.set(xlabel="r (cm), midplane", ylabel="1/s", title="Electron collisions and Milroy's $\\gamma$ (local B$_\\omega$)")
    ax.grid(alpha=0.3, which="both")
    Bl_mid = np.sqrt(st["A2"][:, 0]) / np.where(c.rv > 0, c.rv, np.nan)
    axg = ax.twinx()
    axg.semilogy(rr, c.e * Bl_mid / (c.me * (st["nu_en"] + nu_ei)), color="#16a34a", label=r"$\gamma$ = eB$_\omega$/(m$_e\nu_e$), right axis")
    axg.set_ylabel(r"$\gamma$", color="#16a34a")
    hs_, ls_ = ax.get_legend_handles_labels(); hg, lg = axg.get_legend_handles_labels()
    ax.legend(hs_ + hg, ls_ + lg, frameon=False, fontsize=7.5)
    state_table(fig.add_subplot(gs[1, 3]), lines[::-1])
    save_page(pdf, fig, title + " | particle and force balance")
