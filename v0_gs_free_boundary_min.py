"""v0: barebones free-boundary rigid-rotor GS solver (half domain z >= 0, up-down symmetric).
Uniform bias field, rigid rotor only, one figure.
Delta* psi = -mu0 r J,  J = -A r exp(-lam (psi - psi_O)) inside the vessel,  psi = B0 r^2/2 + psi_pl."""
import numpy as np, scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.sparse.linalg import splu
from scipy.special import ellipk, ellipe
from scipy.optimize import brentq

mu0, e = 4e-7 * np.pi, 1.602e-19
B0 = 20e-4                        # uniform bias field [T]
T_eV = 5.0                        # Te + Ti [eV]
lam = 2 * np.pi * 249.3e3 / T_eV  # e*omega_e/T [1/Wb], synchronous electrons
n_ratio = 3.0                     # n(O-point)/n(separatrix)
Rv, Zv = 0.1575, 0.2377           # vessel [m]
h = 0.005                         # cell size [m]
R_dom, Z_dom = 2 * Rv, round(2 * Zv / h) * h

r, z = np.arange(0, R_dom + h / 2, h), np.arange(0, Z_dom + h / 2, h)
Nr, Nz = r.size, z.size
R, Z = np.meshgrid(r, z, indexing="ij")
idx = np.arange(Nr * Nz).reshape(Nr, Nz)

def G(rp, zp, rc, zc):
    """Flux psi at (rp, zp) per ampere in a loop at (rc, zc)."""
    m = 4 * rp * rc / ((rp + rc) ** 2 + (zp - zc) ** 2)
    return mu0 / (np.pi * np.sqrt(m)) * np.sqrt(rp * rc) * ((1 - m / 2) * ellipk(m) - ellipe(m))

# Delta* with Dirichlet on axis, r = R_dom, z = Z_dom, and dpsi/dz = 0 at z = 0.
I, J = [a.ravel() for a in np.meshgrid(np.arange(1, Nr - 1), np.arange(Nz - 1), indexing="ij")]
k0, ri, lo = idx[I, J], r[I], J > 0
dirich = (R == 0) | (R == r[-1]) | (Z == z[-1])
rows = np.concatenate([k0] * 4 + [k0[lo], idx[dirich]])
cols = np.concatenate([k0, idx[I + 1, J], idx[I - 1, J], idx[I, J + 1], idx[I[lo], J[lo] - 1], idx[dirich]])
vals = np.concatenate([np.full(k0.size, -4 / h**2), 1 / h**2 - 1 / (2 * h * ri), 1 / h**2 + 1 / (2 * h * ri),
                       np.where(J == 0, 2, 1) / h**2, np.full(lo.sum(), 1 / h**2), np.ones(dirich.sum())])
lu = splu(sp.csc_matrix((vals, (rows, cols)), shape=(Nr * Nz,) * 2))

# Plasma cells as filaments; M gives psi on the outer boundary (+ mirror cells at -z).
cell = (R > 0) & (R < Rv) & (Z < Zv)
bnd = dirich & (R > 0)
rc, zc = R[cell], Z[cell]
w = h * h * np.where(zc == 0, 0.5, 1.0)
M = (G(R[bnd][:, None], Z[bnd][:, None], rc, zc) + G(R[bnd][:, None], Z[bnd][:, None], rc, -zc)) * w

def solve(Jc):
    rhs = np.zeros((Nr, Nz)); rhs[cell] = -mu0 * rc * Jc; rhs[bnd] = M @ Jc
    return lu.solve(rhs.ravel()).reshape(Nr, Nz)

# Picard iteration: fix psi at the O-point, the amplitude A = lam p_O follows.
psi_ext = 0.5 * B0 * R**2
psi_O = -np.log(n_ratio) / lam
psi, f = psi_ext.copy(), np.ones(rc.size)            # start: vacuum field, uniform n
for it in range(1000):
    psi1 = solve(-rc * f)
    A = brentq(lambda a: (psi_ext + a * psi1)[cell].min() - psi_O, 0, 1e9)
    psi_new = psi_ext + A * psi1
    err = np.abs(psi_new - psi).max() / np.abs(psi_new).max()
    psi = 0.7 * psi + 0.3 * psi_new
    f = np.exp(-lam * (psi[cell] - psi_O))
    if err < 1e-9:
        break

n = np.where((R < Rv) & (Z < Zv), A / lam * np.exp(-lam * (psi - psi_O)), 0) / (T_eV * e)   # n = p / T, axis included
Bz = np.gradient(psi, h, axis=0) / np.where(R > 0, R, 1); Bz[0] = 2 * psi[1] / h**2
iO = psi[:, 0].argmin(); Rs = np.interp(0, psi[iO:, 0], r[iO:])
print(f"iterations {it + 1}, Ip = {2 * np.sum(-A * rc * f * w):.0f} A, Rs = {100 * Rs:.1f} cm, "
      f"Bz(axis, z=0) = {1e4 * Bz[0, 0]:.1f} G, n_max = {n.max():.1e} m^-3")

fig, (ax, axr) = plt.subplots(1, 2, figsize=(10, 6), layout="constrained", width_ratios=[1, 1.2])
pc = ax.pcolormesh(100 * r, 100 * z, n.T, cmap="Blues", shading="gouraud")
ax.contour(100 * r, 100 * z, psi.T, levels=np.linspace(psi.min(), psi[-1, 0], 25), colors="0.35", linewidths=0.5)
ax.contour(100 * r[1:], 100 * z, psi[1:].T, levels=[0], colors="#c2410c", linewidths=1.5)
ax.plot([0, 100 * Rv, 100 * Rv], [100 * Zv, 100 * Zv, 0], "k", lw=1.2)
ax.set(xlabel="r (cm)", ylabel="z (cm)", aspect="equal", title="n and flux surfaces (quarter plane)")
fig.colorbar(pc, ax=ax, label=r"n (m$^{-3}$)", location="bottom")
axr.plot(100 * r, 1e4 * Bz[:, 0], color="#1f4e79", label=r"B$_z$ (G)")
axr.plot(100 * r, n[:, 0] / n.max() * 20, color="#c2410c", label=r"n / n$_{max}$ $\times$ 20")
axr.axhline(0, color="0.7", lw=0.8); axr.axvline(100 * Rv, color="k", ls=":")
axr.set(xlabel="r (cm), midplane", title="Midplane profiles"); axr.legend(frameon=False)
fig.savefig("v0_gs_free_boundary.png", dpi=110)
plt.show()
