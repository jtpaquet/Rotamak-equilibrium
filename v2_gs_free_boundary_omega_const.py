"""v2: free-boundary GS solver for Q-REX with a constant electron rotation omega_e set by the RMF torque balance.
Half domain z >= 0, up-down symmetric. Same grid, coils and Green's-function boundary as v1.

Physics (ions at rest, isothermal, no inertia, me -> 0)
  Rigid rotor with omega_e < omega_RMF:  J_theta = -e n omega_e r,  n = n_O exp(-lam (psi - psi_O)),  lam = e omega_e / T
  Ohm's law, theta component, integrated over the whole plasma (one value of omega_e):
      RMF torque density (induction-motor drag at the slip omega - omega_e, uniform rotating B_w,
      time- and theta-averaged):  F_rmf = 1/2 sigma B_w^2 (omega - omega_e) r,  sigma = n e^2 / (me nu_e)
      friction:                   F_fric = me n nu_e omega_e r,   nu_e = nu_ei + nu_en
      omega_e = omega Int a dV / Int (a + b) dV,   a = 1/2 sigma B_w^2 r^2,  b = me n nu_e r^2
      locally: omega_e / omega = (gamma^2/2) / (1 + gamma^2/2),  gamma = e B_w / (me nu_e)  (Milroy's gamma)
  omega_e depends on n only through nu_ei, so it is updated inside the Picard loop.
  v1 is the limit gamma >> 1 (omega_e = omega). v3 lets omega_e vary from one flux surface to the next.

Normalisation: fixed trapped flux Phi_trap = 2 pi |psi_O|. n_O, n_O/n_sep, omega_e and Ip are outputs.
"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.special import ellipk, ellipe
from scipy.optimize import brentq

mu0, e, me, kB = 4e-7 * np.pi, 1.602e-19, 9.109e-31, 1.381e-23
I_coil = 8.48                     # bias coil current [A], shunt scale: shots 4930/4931 (5 batteries, no shunt) -> 17.9 G at the centre
T_eV = 5.0                        # Te + Ti ~ Te [eV]       (placeholder; Ti << Te assumed for collisions)
w_rmf = 2 * np.pi * 249.3e3       # RMF angular frequency [rad/s]
B_w = 5e-4                        # RMF amplitude [T], uniform: full penetration   (placeholder)
Phi_trap = 2.2e-5                 # trapped flux 2 pi |psi_O| [Wb]   (v1 value: n_O/n_sep = 3, synchronous, 5 eV)
p_fill, T_gas = 50e-3 * 133.32, 300.0   # argon fill pressure [Pa] and gas temperature [K]
sigma_en, lnL = 1e-19, 10.0       # e-Ar momentum-transfer cross-section [m^2] (few eV), Coulomb logarithm

n_n = p_fill / (kB * T_gas)                                  # neutral density [m^-3]
v_e = np.sqrt(8 * T_eV * e / (np.pi * me))                   # mean electron speed [m/s]
nu_en = n_n * sigma_en * v_e                                 # electron-neutral collisions [1/s]
nu_ei = lambda n: 2.91e-12 * n * lnL * T_eV**-1.5            # electron-ion collisions [1/s] (NRL)
lam_sync = w_rmf / T_eV                                      # e*omega/T for synchronous electrons [1/Wb]
psi_O = -Phi_trap / (2 * np.pi)

# Vessel main body: 315.0 mm diameter x 475.4 mm tall (plasma allowed inside).
Rv, Zv = 0.1575, 0.2377
# Bias coils (measurements/bias_coils, jtpaquet/Hall-probe-paper Sec. 5): two uniform-J rectangles, r = 15.60-17.35 cm,
# z = +-(24.22-26.20) cm, each carrying N_turns * I_coil in the same sense. N_turns = 169 effective turns comes from the
# fit to the three-axis DC scan, with I read on the 0.25 ohm shunt (the winding has 150 turns; the shunt reads low).
# Only N_turns * I_coil enters the field, and I_coil is on the same shunt scale, so the shunt calibration cancels.
R_in_c, R_out_c, z_lo_c, z_hi_c, N_turns = 0.1560, 0.1735, 0.2422, 0.2620, 169

# Computational domain = 2x vessel, 0.5 cm cells.
h = 0.005
R_dom, Z_dom = 2 * Rv, round(2 * Zv / h) * h        # 31.5 cm, 47.5 cm
Nr, Nz = round(R_dom / h) + 1, round(Z_dom / h) + 1  # 64 x 96 nodes
r, z = np.linspace(0, R_dom, Nr), np.linspace(0, Z_dom, Nz)
R, Z = np.meshgrid(r, z, indexing="ij")
N, idx = Nr * Nz, np.arange(Nr * Nz).reshape(Nr, Nz)

def G(rp, zp, rc, zc):
    """Flux psi at (rp, zp) per ampere in a loop at (rc, zc)."""
    m = 4 * rp * rc / ((rp + rc) ** 2 + (zp - zc) ** 2)
    k = np.sqrt(m)
    return mu0 / (np.pi * k) * np.sqrt(rp * rc) * ((1 - m / 2) * ellipk(m) - ellipe(m))

# Delta* operator. Dirichlet: axis (psi=0), r=R_dom, z=Z_dom. Neumann dpsi/dz=0 at z=0 (ghost node).
I, J = [a.ravel() for a in np.meshgrid(np.arange(1, Nr - 1), np.arange(Nz - 1), indexing="ij")]
k0, ri, lo = idx[I, J], r[I], J > 0
rows = [k0, k0, k0, k0, k0[lo]]
cols = [k0, idx[I + 1, J], idx[I - 1, J], idx[I, J + 1], idx[I[lo], J[lo] - 1]]
vals = [np.full(k0.size, -4 / h**2), 1 / h**2 - 1 / (2 * h * ri),
        1 / h**2 + 1 / (2 * h * ri), np.where(J == 0, 2, 1) / h**2, np.full(lo.sum(), 1 / h**2)]
dirich = (R == 0) | (R == R_dom) | (Z == Z_dom)
rows.append(idx[dirich]); cols.append(idx[dirich]); vals.append(np.ones(dirich.sum()))
L = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
lu = splu(L)

# Current-carrying cells as filaments. M maps J on the cells -> psi on the outer boundary.
bnd = dirich & (R > 0)
rb, zb = R[bnd][:, None], Z[bnd][:, None]

def sources(mask):
    rc, zc = R[mask], Z[mask]
    w = h * h * np.where(zc == 0, 0.5, 1.0)          # midplane cells: half in this half domain
    return w, (G(rb, zb, rc, zc) + G(rb, zb, rc, -zc)) * w   # + mirror cell at -z

def solve(mask, Jc, M):
    """psi from current density Jc on the cells of mask: Green's sum on the boundary, FD inside."""
    rhs = np.zeros((Nr, Nz)); rhs[mask] = -mu0 * R[mask] * Jc
    rhs[bnd] = M @ Jc
    return lu.solve(rhs.ravel()).reshape(Nr, Nz)

# psi_ext: computed once on every node (not gridded: the bundle is only 3-4 cells), as a Green's sum over 8 x 8
# Gauss-Legendre filaments per coil rectangle (|B| to 1e-6 in the vessel). The mirror gives the z < 0 coil.
xg, wg = np.polynomial.legendre.leggauss(8)
rf, zf = [a.ravel() for a in np.meshgrid((R_in_c + R_out_c + (R_out_c - R_in_c) * xg) / 2,
                                        (z_lo_c + z_hi_c + (z_hi_c - z_lo_c) * xg) / 2, indexing="ij")]
wf = np.outer(wg, wg).ravel() / 4                    # fraction of the coil current in each filament (sums to 1)
I_fil = N_turns * I_coil * wf
Rp = np.where(R > 0, R, h)[..., None]                # axis: psi = 0, set below
psi_ext = np.sum(I_fil * (G(Rp, Z[..., None], rf, zf) + G(Rp, Z[..., None], rf, -zf)), axis=-1)
psi_ext[0] = 0.0

def Bz_axis(zq):
    """Exact vacuum Bz [T] on the axis at height zq, from the filaments."""
    return sum(np.sum(I_fil * mu0 * rf**2 / (2 * (rf**2 + (zq - s * zf) ** 2) ** 1.5)) for s in (1, -1))

B0 = Bz_axis(0.0)                                    # bias field at the vessel centre [T]

cell = (R > 0) & (R < Rv) & (Z < Zv)
w, M = sources(cell)
rc = R[cell]

def force_residual(psi, A, f):
    """|J x B - grad p| / |grad p| (rms over plasma cells), J from Ampere = -Delta* psi / (mu0 r)."""
    J_amp = -(L @ (psi - psi_ext).ravel()).reshape(Nr, Nz)[cell] / (mu0 * rc)   # Delta* psi_ext = 0 in the vessel
    J_mod = -A * rc * f
    B = np.hypot(np.gradient(psi, h, axis=0), np.gradient(psi, h, axis=1))[cell] / rc
    return np.sqrt(np.sum(((J_amp - J_mod) * B) ** 2 * w) / np.sum((J_mod * B) ** 2 * w))

def picard_step(psi, f):
    """One linear solve with the current shape f; the amplitude A keeps psi_O fixed."""
    psi1 = solve(cell, -rc * f, M)
    A = brentq(lambda a: (psi_ext + a * psi1)[cell].min() - psi_O, 0, 1e9)
    psi_new = psi_ext + A * psi1
    return psi_new, A, np.abs(psi_new - psi).max() / np.abs(psi_new).max()

# ---- Rigid rotor with constant omega_e:  J = -A r g,  g = exp(-(omega_e/T_eV)(psi - psi_O)),  A = e n_O omega_e.
def omega_const(n_cells):
    """omega_e from the torque balance integrated over the whole plasma."""
    nu = nu_en + nu_ei(n_cells)
    a = 0.5 * (n_cells * e**2 / (me * nu)) * B_w**2 * rc**2     # RMF drive per unit slip
    b = me * n_cells * nu * rc**2                                # friction per unit omega_e
    vol = rc * w
    return w_rmf * np.sum(a * vol) / np.sum((a + b) * vol)

def run(psi, f, we, update_omega=True):
    """Picard iteration from (psi, f, omega_e). Returns the converged state and its history."""
    res, hist = [], []
    for it in range(2000):
        psi_new, A, err = picard_step(psi, f)
        psi = 0.7 * psi + 0.3 * psi_new
        g = np.exp(-we / T_eV * (psi[cell] - psi_O))
        we_old = we
        if update_omega:
            we = 0.5 * we + 0.5 * omega_const(A / (e * we) * g)  # n = A / (e omega_e) g, relaxed
            g = np.exp(-we / T_eV * (psi[cell] - psi_O))
        A_new = A * we / we_old                                  # keep n_O fixed while omega_e moves
        f = g
        res.append(force_residual(psi, A_new, f)); hist.append(we / w_rmf)
        if err < 1e-9 and abs(we - we_old) < 1e-9 * we:
            break
    return dict(psi=psi, A=A_new, we=we, res=res, hist=hist, its=it + 1)

# Start 1: vacuum field, uniform density (1e18 m^-3) for the first omega_e.
we_uniform = omega_const(np.full(rc.size, 1e18))
start_uniform = run(psi_ext.copy(), np.ones(rc.size), we_uniform)
# Start 2: the v1 equilibrium (synchronous rigid rotor, same trapped flux), then switch on the torque balance.
v1 = run(psi_ext.copy(), np.ones(rc.size), w_rmf, update_omega=False)
start_v1 = run(v1["psi"], np.exp(-lam_sync * (v1["psi"][cell] - psi_O)), w_rmf)
sol = {"Final (start: uniform n)": start_uniform, "Final (start: v1)": start_v1}

# ---- Results
vessel = (R < Rv) & (Z < Zv)                       # plasma region, axis included

def fields(s=None):
    """n [m^-3], J_theta [A/m^2], Bz [T] on the half-domain grid (s None: vacuum)."""
    ps = s["psi"] if s else psi_ext
    if s:
        g = np.where(vessel, np.exp(-s["we"] / T_eV * (ps - psi_O)), 0)
        n, Jt = s["A"] / (e * s["we"]) * g, -s["A"] * R * g
    else:
        n = Jt = np.zeros_like(ps)
    Bz = np.gradient(ps, h, axis=0) / np.where(R > 0, R, 1)
    Bz[0] = 2 * ps[1] / h**2
    return n, Jt, Bz

gamma0 = e * B_w / (me * nu_en)
print(f"coils: {N_turns} x {I_coil:.2f} A -> Bz = {1e4 * B0:.2f} G at centre. Neutrals {n_n:.1e} m^-3, nu_en = {nu_en:.1e} 1/s, "
      f"gamma (neutrals only) = {gamma0:.2f} -> omega_e/omega = {gamma0**2 / 2 / (1 + gamma0**2 / 2):.4f}")
print(f"v1 (synchronous) used as start: {v1['its']} iterations")
for name, s in sol.items():
    ps = s["psi"]; mid = ps[:, 0]; iO = mid.argmin()
    Rs = np.interp(0, mid[iO:], r[iO:])
    n, Jt, Bz = fields(s)
    print(f"{name:25s}: iterations {s['its']}, omega_e/omega = {s['we'] / w_rmf:.4f}, Ip = {2 * np.sum(Jt[cell] * w):.0f} A, "
          f"Rs = {100 * Rs:.1f} cm, Bz(axis, z=0) = {1e4 * Bz[0, 0]:.1f} G, n_O = {n.max():.2e} m^-3, "
          f"n_O/n_sep = {np.exp(-s['we'] / T_eV * psi_O):.3f}, force residual {s['res'][-1]:.1e}")
n_c = fields(start_uniform)[0][cell]
nei = nu_ei(n_c)
frac = np.sum(n_c * nei * rc**2 * rc * w) / np.sum(n_c * (nei + nu_en) * rc**2 * rc * w)   # torque-weighted
print(f"friction: nu_en = {nu_en:.2e} 1/s, nu_ei = {nei.min():.2e}-{nei.max():.2e} 1/s -> "
      f"electron-ion share {100 * frac:.0f}%, electron-neutral share {100 * (1 - frac):.0f}%")
d = np.abs(start_uniform["psi"] - start_v1["psi"]).max() / np.abs(start_v1["psi"]).max()
print(f"difference between the two final states: max|dpsi|/max|psi| = {d:.1e}")

# ---- Plot: vacuum, final from uniform n, final from v1, omega_e history, then 1-D cuts and convergence.
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def full(F):
    """Half-domain field (r >= 0, z >= 0) -> full cross-section (x = +-r, z = +-z)."""
    F = np.concatenate([F[:, :0:-1], F], axis=1)
    return np.concatenate([F[:0:-1, :], F], axis=0)

X, Zf = 100 * np.r_[-r[:0:-1], r], 100 * np.r_[-z[:0:-1], z]
colors = ("#1f4e79", "#c2410c")
states = [("Vacuum (coils only)", psi_ext, fields(), dict(ls="--", color="0.45"))]
states += [(name, s["psi"], fields(s), dict(ls=ls, color=c))
           for (name, s), c, ls in zip(sol.items(), colors, ("-", (0, (4, 3))))]
psi_ref = start_uniform["psi"]
iO = round(0.08 / h)                                # axial cut at r = 8 cm, as in v1
levels = np.linspace(psi_ref.min(), psi_ext[-1, 0], 25)
levels = np.r_[np.linspace(psi_O, 0, 7)[1:-1], levels[levels > 0]]   # 5 closed surfaces + open field lines

nmax = max(F[0].max() for _, _, F, _ in states)
nmin = min(F[0][vessel].min() for _, _, F, _ in states[1:])   # lowest plasma density in the vessel
n_lo = np.percentile(np.concatenate([F[0][vessel] for _, _, F, _ in states[1:]]), 10)  # colour floor: corners saturate

inside = full(np.where(vessel, 1, 0)).T > 0          # chamber mask on the full cross-section
fig = plt.figure(figsize=(14, 8.5), layout="constrained")
gs = fig.add_gridspec(3, 4, height_ratios=[2.6, 1, 1], width_ratios=[1, 1, 1, 0.9])
for k, (title, ps, (n, Jt, Bz), _) in enumerate(states):
    ax = fig.add_subplot(gs[0, k])
    if k > 0:
        pc = ax.pcolormesh(X, Zf, np.ma.masked_where(~inside, full(n).T), cmap="Blues", shading="gouraud",
                           vmin=n_lo, vmax=nmax)
    ax.contour(X, Zf, full(ps).T, levels=levels, colors="0.3", linewidths=0.5, linestyles="solid")
    ps_sep = ps.copy(); ps_sep[0] = ps[1]
    ax.contour(X, Zf, full(ps_sep).T, levels=[0], colors="#c2410c", linewidths=1.5)
    ax.add_patch(Rectangle((-100 * Rv, -100 * Zv), 200 * Rv, 200 * Zv, fill=False, lw=1.2, ec="k"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            ax.add_patch(Rectangle((100 * (R_in_c if sx > 0 else -R_out_c), 100 * (z_lo_c if sz > 0 else -z_hi_c)),
                                   100 * (R_out_c - R_in_c), 100 * (z_hi_c - z_lo_c), color="#b45309", zorder=5))
    ax.axvline(100 * r[iO], color="0.5", ls=":", lw=1)
    if k > 0:                                      # total plasma current, both halves
        title += f"\nI$_p$ = {2 * np.sum(Jt[cell] * w):.0f} A"
    ax.set(title=title, xlabel="r (cm)", aspect="equal")
    if k == 0:
        ax.set_ylabel("z (cm)")
fig.colorbar(pc, ax=fig.axes[1:3], label=r"n (m$^{-3}$), floor at 10th percentile", shrink=0.8, extend="min")

axw = fig.add_subplot(gs[0, 3])
for (name, s), c, (_, _, _, st) in zip(sol.items(), colors, states[1:]):
    axw.semilogy(np.arange(1, len(s["hist"]) + 1), s["hist"], lw=1.4, label=name.split(": ")[1].rstrip(")"),
                 color=c, ls=st["ls"])
axw.set(xlabel="Picard iteration", ylabel=r"$\omega_e/\omega_{RMF}$", title=r"Electron rotation $\omega_e$")
axw.grid(alpha=0.3, which="both")
axw.legend(frameon=False, fontsize=8, title="start", title_fontsize=8)

axc = fig.add_subplot(gs[1:, 3])
for (name, s), c, (_, _, _, st) in zip(sol.items(), colors, states[1:]):
    axc.semilogy(np.arange(1, len(s["res"]) + 1), s["res"], color=c, ls=st["ls"], lw=1.4,
                 label=name.split(": ")[1].rstrip(")"))
axc.set(xlabel="Picard iteration", ylabel=r"|J$\times$B $-$ $\nabla$p| / |$\nabla$p| (rms)",
        title="Force balance residual")
axc.grid(alpha=0.3, which="both")
axc.legend(frameon=False, fontsize=8, title="start", title_fontsize=8)

zfull = 100 * np.r_[-z[:0:-1], z]
cut_z = lambda F: np.r_[F[iO, :0:-1], F[iO]]
cuts = [(r"n (m$^{-3}$)", 0, 1), (r"B$_z$ (G)", 2, 1e4), (r"J$_\theta$ (kA/m$^2$)", 1, 1e-3)]
for col, (label, q, scale) in enumerate(cuts):
    axr = fig.add_subplot(gs[1, col])
    axz = fig.add_subplot(gs[2, col])
    for title, _, F, style in states:
        axr.plot(100 * r, scale * F[q][:, 0], lw=1.4, label=title.split(" (")[0] if "Vac" in title
                 else "start: " + title.split(": ")[1].rstrip(")"), **style)
        axz.plot(zfull, scale * cut_z(F[q]), lw=1.4, **style)
    for ax_ in (axr, axz):
        ax_.axhline(0, color="0.7", lw=0.8)
        ax_.set_ylabel(label)
    axr.axvline(100 * Rv, color="k", ls=":", lw=1)
    axz.axvline(-100 * Zv, color="k", ls=":", lw=1); axz.axvline(100 * Zv, color="k", ls=":", lw=1)
    if q == 0:                                     # density: zoom on the plasma inside the vessel (0 outside)
        for ax_, vals in ((axr, [F[0][vessel[:, 0], 0] for _, _, F, _ in states[1:]]),
                          (axz, [F[0][iO, vessel[iO]] for _, _, F, _ in states[1:]])):
            lo_, hi_ = min(v.min() for v in vals), max(v.max() for v in vals)
            ax_.set_ylim(lo_ - 0.1 * (hi_ - lo_), hi_ + 0.1 * (hi_ - lo_))
    axr.set_xlabel("r (cm), midplane z = 0")
    axz.set_xlabel(f"z (cm), at r = {100 * r[iO]:.1f} cm")
    if col == 0:
        axr.legend(frameon=False, fontsize=8)
fig.suptitle(f"v2, constant $\\omega_e$ from torque balance. B$_0$ = {1e4 * B0:.1f} G, T = {T_eV} eV, "
             f"B$_\\omega$ = {1e4 * B_w:.0f} G, $\\Phi_{{trap}}$ = {1e6 * Phi_trap:.0f} $\\mu$Wb, "
             f"Ar {1e3 * p_fill / 133.32:.0f} mTorr. Orange contour: separatrix. Brown: coils. Black: vessel.", fontsize=10)
fig.savefig("v2_gs_free_boundary_omega_const.png", dpi=130)
plt.show()
