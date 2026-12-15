"""Minimal free-boundary rigid-rotor GS solver for Q-REX (half domain z >= 0, up-down symmetric).
Delta* psi = -mu0 r J,  J = -lam p0 r exp(-lam psi) inside the vessel,  psi = psi_ext + psi_pl.
Vessel from jtpaquet/FRCvisualization (frc_viz.chamber). Bias coils from the DC field scan (measurements/bias_coils)."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.special import ellipk, ellipe
from scipy.optimize import brentq

mu0, e = 4e-7 * np.pi, 1.602e-19
I_coil = 8.48                     # bias coil current [A], shunt scale: shots 4930/4931 (5 batteries, no shunt) -> 17.9 G at the centre; negative for shot 4930
T_eV = 5.0                        # Te + Ti [eV]        (placeholder)
lam = 2 * np.pi * 249.3e3 / T_eV  # e*omega_e/T [1/Wb], synchronous electrons
n_ratio = 3.0                     # n(O-point)/n(separatrix), sets plasma strength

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

# Step 1: current-carrying cells as filaments. M maps J on the cells -> psi on the outer boundary.
bnd = dirich & (R > 0)                               # axis has psi = 0, no G needed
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

# Step 2: Picard iteration on the plasma. Fix psi at the O-point; the current amplitude A follows.
cell = (R > 0) & (R < Rv) & (Z < Zv)
w, M = sources(cell)
rc = R[cell]
psi_O = -np.log(n_ratio) / lam                       # trapped flux, shared by both profiles

# Pressure profiles, with J = r p'(psi) = -A r f(psi):
#   rigid rotor:  p = (A/lam) exp(-lam (psi - psi_O)),  f = exp(-lam (psi - psi_O))   (everywhere in the vessel)
#   Solov'ev:     p = A (-psi) inside the separatrix (p_s = 0),  f = 1 for psi < 0, else 0   (Petrov 2010)
profiles = {"Rigid rotor": lambda ps: np.exp(-lam * (ps - psi_O)),
            "Solov'ev": lambda ps: (ps < 0).astype(float)}
pressure = {"Rigid rotor": lambda ps, A: A / lam * np.exp(-lam * (ps - psi_O)),
            "Solov'ev": lambda ps, A: A * np.clip(-ps, 0, None)}

def force_residual(psi, A, f):
    """|J x B - grad p| / |grad p| (rms over plasma cells), with J from Ampere, J = -Delta* psi / (mu0 r).
    grad p = p'(psi) grad psi with p' = J_model / r, so the residual reduces to |J - J_model| |B|."""
    J_amp = -(L @ (psi - psi_ext).ravel()).reshape(Nr, Nz)[cell] / (mu0 * rc)   # Delta* psi_ext = 0 in the vessel
    J_mod = -A * rc * f
    B = np.hypot(np.gradient(psi, h, axis=0), np.gradient(psi, h, axis=1))[cell] / rc
    return np.sqrt(np.sum(((J_amp - J_mod) * B) ** 2 * w) / np.sum((J_mod * B) ** 2 * w))

def equilibrium(shape, psi):
    f = np.ones(rc.size) if psi is psi_ext else shape(psi[cell])  # from vacuum: start with uniform n
    res = []
    for it in range(2000):
        psi1 = solve(cell, -rc * f, M)               # psi_pl for unit amplitude (linear in it)
        A = brentq(lambda a: (psi_ext + a * psi1)[cell].min() - psi_O, 0, 1e9)
        psi_new = psi_ext + A * psi1
        err = np.abs(psi_new - psi).max() / np.abs(psi_new).max()
        psi = 0.7 * psi + 0.3 * psi_new
        f = shape(psi[cell])
        res.append(force_residual(psi, A, f))
        if err < 1e-9:
            break
    return psi, A, it + 1, res

sol = {}
sol["Rigid rotor"] = equilibrium(profiles["Rigid rotor"], psi_ext)
sol["Solov'ev"] = equilibrium(profiles["Solov'ev"], sol["Rigid rotor"][0])  # start from the rigid rotor

iv = round(Zv / h)
print(f"coils: {N_turns} x {I_coil:.2f} A -> Bz = {1e4 * B0:.2f} G at centre, "
      f"vacuum Bz on axis at vessel end = {1e4 * Bz_axis(Zv):.1f} G")
for name, (ps, A, its, res) in sol.items():
    mid = ps[:, 0]; iO = mid.argmin()
    Rs = np.interp(0, mid[iO:], r[iO:])
    Ip = 2 * np.sum(-A * rc * profiles[name](ps[cell]) * w)
    print(f"{name:12s}: iterations {its}, Ip = {Ip:.0f} A, Rs = {100 * Rs:.1f} cm, R0/Rs = {r[iO] / Rs:.2f}, "
          f"Bz(axis, z=0) = {2e4 * ps[1, 0] / h**2:.1f} G, force residual {res[-1]:.1e}, n_max = {pressure[name](ps, A)[cell].max() / (T_eV * e):.1e} m^-3")

# Plot: device upright (r horizontal, z vertical): vacuum, rigid rotor, Solov'ev, then 1-D cuts.
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

vessel = (R < Rv) & (Z < Zv)                       # plasma region, axis included

def fields(ps, name=None, A=0.0):
    """n [m^-3], J_theta [A/m^2], Bz [T] on the half-domain grid (name None: vacuum)."""
    p = np.where(vessel, pressure[name](ps, A), 0.0) if name else np.zeros_like(ps)
    f = np.where(vessel, profiles[name](ps), 0.0) if name else np.zeros_like(ps)
    Bz = np.gradient(ps, h, axis=0) / np.where(R > 0, R, 1)
    Bz[0] = 2 * ps[1] / h**2                       # on axis: psi ~ Bz r^2 / 2
    return p / (T_eV * e), -A * R * f, Bz

def full(F):
    """Half-domain field (r >= 0, z >= 0) -> full cross-section (x = +-r, z = +-z)."""
    F = np.concatenate([F[:, :0:-1], F], axis=1)
    return np.concatenate([F[:0:-1, :], F], axis=0)

X, Zf = 100 * np.r_[-r[:0:-1], r], 100 * np.r_[-z[:0:-1], z]
psi_rr = sol["Rigid rotor"][0]
iO = psi_rr[:, 0].argmin()                         # axial cuts at the rigid-rotor O-point radius
states = [("Vacuum (coils only)", psi_ext, fields(psi_ext), dict(ls="--", color="0.45"))]
states += [(name, ps, fields(ps, name, A), dict(ls="-", color=c))
           for (name, (ps, A, _, _)), c in zip(sol.items(), ("#1f4e79", "#c2410c"))]
levels = np.linspace(psi_rr.min(), psi_ext[-1, 0], 25)   # O-point to domain edge at midplane
nmax = max(F[0].max() for _, _, F, _ in states)

fig = plt.figure(figsize=(14, 8.5), layout="constrained")
gs = fig.add_gridspec(3, 4, height_ratios=[2.6, 1, 1], width_ratios=[1, 1, 1, 0.9])
for k, (title, ps, (n, Jt, Bz), _) in enumerate(states):
    ax = fig.add_subplot(gs[0, k])
    if k > 0:                                      # vacuum panel: field lines only
        pc = ax.pcolormesh(X, Zf, np.ma.masked_equal(full(n).T, 0), cmap="Blues", vmin=0, vmax=nmax, shading="gouraud")
    ax.contour(X, Zf, full(ps).T, levels=levels, colors="0.35", linewidths=0.5)
    ps_sep = ps.copy(); ps_sep[0] = ps[1]           # axis takes its neighbour's sign: only the separatrix is drawn
    ax.contour(X, Zf, full(ps_sep).T, levels=[0], colors="#c2410c", linewidths=1.5)
    ax.add_patch(Rectangle((-100 * Rv, -100 * Zv), 200 * Rv, 200 * Zv, fill=False, lw=1.2, ec="k"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            ax.add_patch(Rectangle((100 * (R_in_c if sx > 0 else -R_out_c), 100 * (z_lo_c if sz > 0 else -z_hi_c)),
                                   100 * (R_out_c - R_in_c), 100 * (z_hi_c - z_lo_c), color="#b45309", zorder=5))
    ax.axvline(100 * r[iO], color="0.5", ls=":", lw=1)  # axial cut at the O-point radius
    if k > 0:                                      # total plasma current, both halves
        title += f"\nI$_p$ = {2 * np.sum(Jt[cell] * w):.0f} A"
    ax.set(title=title, xlabel="r (cm)", aspect="equal")
    if k == 0:
        ax.set_ylabel("z (cm)")
fig.colorbar(pc, ax=fig.axes[1:3], label=r"n (m$^{-3}$)", shrink=0.8)

# Convergence: force-balance residual |J x B - grad p| / |grad p| versus Picard iteration.
axc = fig.add_subplot(gs[1:, 3])
for (name, (_, _, _, res)), c in zip(sol.items(), ("#1f4e79", "#c2410c")):
    axc.semilogy(np.arange(1, len(res) + 1), res, color=c, lw=1.4, label=name)
axc.set(xlabel="Picard iteration", ylabel=r"|J$\times$B $-$ $\nabla$p| / |$\nabla$p| (rms)",
        title="Force balance residual")
axc.grid(alpha=0.3, which="both")
axc.legend(frameon=False, fontsize=8)

# 1-D cuts: midplane (z = 0) versus r, and along r = R0 (O-point: B = 0, n max) versus z.
Rs = np.interp(0, psi_rr[iO:, 0], r[iO:])
zfull = 100 * np.r_[-z[:0:-1], z]
cut_z = lambda F: np.r_[F[iO, :0:-1], F[iO]]
cuts = [(r"n (m$^{-3}$)", 0, 1), (r"B$_z$ (G)", 2, 1e4), (r"J$_\theta$ (kA/m$^2$)", 1, 1e-3)]
for col, (label, q, scale) in enumerate(cuts):
    axr = fig.add_subplot(gs[1, col])
    axz = fig.add_subplot(gs[2, col])
    for title, _, F, style in states:
        axr.plot(100 * r, scale * F[q][:, 0], lw=1.4, label=title.split(" (")[0], **style)
        axz.plot(zfull, scale * cut_z(F[q]), lw=1.4, **style)
    for ax_ in (axr, axz):
        ax_.axhline(0, color="0.7", lw=0.8)
        ax_.set_ylabel(label)
    axr.axvline(100 * Rs, color="#c2410c", ls=":", lw=1)
    axr.axvline(100 * Rv, color="k", ls=":", lw=1)
    axz.axvline(-100 * Zv, color="k", ls=":", lw=1); axz.axvline(100 * Zv, color="k", ls=":", lw=1)
    axr.set_xlabel("r (cm), midplane z = 0")
    axz.set_xlabel(f"z (cm), at r = R$_0$ = {100 * r[iO]:.1f} cm")
    if col == 0:
        axr.legend(frameon=False, fontsize=8)
fig.suptitle(f"B$_0$ = {1e4 * B0:.1f} G (I = {I_coil:.2f} A x {N_turns} turns), T = {T_eV} eV, n$_O$/n$_{{sep}}$ = {n_ratio:g} "
             f"(same trapped flux for both profiles). Orange contour: separatrix. Brown: coils. Black: vessel.",
             fontsize=10)
fig.savefig("v1_gs_free_boundary.png", dpi=130)
plt.show()