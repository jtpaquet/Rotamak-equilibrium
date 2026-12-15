"""v3 core: one solver shared by the five v3 ideas, each idea switching on more physics.

Same grid, coils and free-boundary Green's-function boundary as v1/v2 (half domain z >= 0, up-down symmetric).
New: the density is no longer a Boltzmann factor with a free amplitude. It solves a particle balance with a
source (ionisation by the RMF-heated electrons) and a sink (the vessel wall).

Momentum balance of the plasma, poloidal part, ions at rest except for a slow diffusive drift through the neutrals:
    0 = J x B - grad p - M n nu_in u,   J x B = (J_theta / r) grad psi = -e n omega_e grad psi
so the particle flux Gamma = n u is a drift-diffusion flux (ions are unmagnetised and collisional at 50 mTorr):
    Gamma = -D (grad n + n grad U),   D = mu_i (Te + Ti),   U = (e / T) Int omega_e(psi) dpsi
    div Gamma = S = n_n K_iz(Te) n            (ionisation, uniform Te)
GS (v1/v2) is the limit Gamma -> 0, where n = n_O exp(-U) (Boltzmann). The wall sink makes Gamma nonzero, so part of
grad p is carried by the neutral drag instead of J x B: the "force-balance residual" of v1/v2 becomes the drag.
With n = exp(-U) g the operator is symmetric, -div(D e^-U grad g) = nu e^-U g: a generalised eigenproblem whose
lowest eigenvalue nu is the ionisation frequency the plasma needs. Setting n_n K_iz(Te) = nu gives Te.

Options (see IDEAS below), each idea adds to the previous one:
    collisions  'v2'         sigma_en = 1e-19 m^2, lnL = 10 (as v2)  |  'lieberman'  K_el(Te) for argon, NRL lnL
    wall        'dirichlet'  n = 0 at the wall                       |  'bohm'       Gamma = n u_B at the sheath edge
    power_balance False: B_w fixed  |  True: B_w set so that the absorbed RMF power pays for the ionisation losses
    omega       'const'      one omega_e from the torque balance over the whole plasma (v2)
                'psi'        omega_e(psi) from the torque balance on each flux surface
    rmf         'uniform'    B_w uniform (full penetration)  |  'penetration'  B_w(r, z) from the skin effect at the slip
                'closed'     as 'penetration', with the n = 1 current closed inside the vessel, J.n = 0 at the walls
                             (idea 6C candidate, see the section 'idea 6C' below)
    norm        'nO'         fixed peak density n_O (v2's value): Phi_trap, Ip and Rs are outputs
                'phi'        fixed trapped flux Phi_trap (as v2). Has no solution once Te comes from the particle
                             balance (~1.6 eV): e-i friction then caps the current below the 22 uWb of v2
                'power'      fixed absorbed RMF power P_in: n_O is an output too
    energy      'uniform'    one Te from the particle balance (ideas 1-5)
                'psi'        Te(psi) from the electron energy balance on each flux surface, its level from the particle
                             balance (idea 6A candidate, see the section 'idea 6A' below)
"""
import contextlib, io, runpy, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh, spsolve
from scipy.special import ellipk, ellipe
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
mu0, e, me, kB, amu = 4e-7 * np.pi, 1.602e-19, 9.109e-31, 1.381e-23, 1.6605e-27
M_Ar = 39.948 * amu
N0 = 2.687e25                      # Loschmidt number [m^-3], reference density of the reduced mobility

BASE = dict(
    I_coil=8.48, N_turns=169,     # bias coils (main README): 17.9 G at the centre
    p_mTorr=50.0, T_gas=300.0,    # argon fill
    Ti_eV=0.026,                  # ions at the gas temperature (collisional with the neutrals)
    f_rmf=249.3e3,
    B_w=5e-4,                     # RMF amplitude, vacuum [T] (v2 placeholder; an output with power_balance)
    Phi_trap=2.2e-5,              # trapped flux [Wb] for norm = 'phi' (v2 value)
    n_O=1.94e19,                  # peak density [m^-3] for norm = 'nO' (v2's peak density)
    P_in=600.0,                   # absorbed RMF power [W] for norm = 'power'
    K0_mob=1.53e-4,               # reduced mobility of Ar+ in Ar [m^2/(V s)], low field (Ellis et al. 1976)
    norm="nO", collisions="v2", wall="dirichlet", power_balance=False, omega="const", rmf="uniform",
    energy="uniform",
)
IDEAS = {1: dict(BASE)}
IDEAS[2] = {**IDEAS[1], "collisions": "lieberman", "wall": "bohm", "power_balance": True}
IDEAS[3] = {**IDEAS[2], "omega": "psi"}
IDEAS[4] = {**IDEAS[3], "rmf": "penetration"}
IDEAS[5] = {**IDEAS[4], "norm": "power"}
IDEAS["6A"] = {**IDEAS[5], "energy": "psi"}      # candidate for idea 6: electron energy balance, Te(psi)
IDEAS["6C"] = {**IDEAS[5], "rmf": "closed", "relax_we": 0.3}   # candidate for idea 6: n = 1 RMF current closed in the vessel
IDEAS[6] = {**IDEAS["6C"], "energy": "psi"}       # idea 6: both (idea 6B, metastable stepwise ionisation: not kept)

# ---------------------------------------------------------------- geometry, grid, coils (as v2)
Rv, Zv = 0.1575, 0.2377
R_in_c, R_out_c, z_lo_c, z_hi_c = 0.1560, 0.1735, 0.2422, 0.2620
h = 0.005
R_dom, Z_dom = 2 * Rv, round(2 * Zv / h) * h
Nr, Nz = round(R_dom / h) + 1, round(Z_dom / h) + 1
r, z = np.linspace(0, R_dom, Nr), np.linspace(0, Z_dom, Nz)
assert abs(r[1] - h) < 1e-12 and abs(z[1] - h) < 1e-12, "R_dom and Z_dom must be multiples of h"
R, Z = np.meshgrid(r, z, indexing="ij")
idx = np.arange(Nr * Nz).reshape(Nr, Nz)
z_sensor = 0.098                   # Hall sensor, on the axis [m]


def assemble(rows, cols, vals, n):
    """Sparse n x n matrix from lists of (row, column, value) arrays; repeated entries are summed."""
    cat = lambda arrays: np.concatenate([np.ravel(a) for a in arrays])
    return sp.csc_matrix((cat(vals), (cat(rows), cat(cols))), shape=(n, n))


def G(rp, zp, rc, zc):
    """Flux psi at (rp, zp) per ampere in a loop at (rc, zc)."""
    m = 4 * rp * rc / ((rp + rc) ** 2 + (zp - zc) ** 2)
    k = np.sqrt(m)
    return mu0 / (np.pi * k) * np.sqrt(rp * rc) * ((1 - m / 2) * ellipk(m) - ellipe(m))


# GS operator psi_rr - psi_r / r + psi_zz, mirror at z = 0, Dirichlet on the axis and on the outer boundary
I_, J_ = [a.ravel() for a in np.meshgrid(np.arange(1, Nr - 1), np.arange(Nz - 1), indexing="ij")]
k0, ri, lo = idx[I_, J_], r[I_], J_ > 0
dirich = (R == 0) | (R == R_dom) | (Z == Z_dom)
lu = splu(assemble(
    [k0, k0, k0, k0, k0[lo], idx[dirich]],
    [k0, idx[I_ + 1, J_], idx[I_ - 1, J_], idx[I_, J_ + 1], idx[I_[lo], J_[lo] - 1], idx[dirich]],
    [np.full(k0.size, -4 / h**2), 1 / h**2 - 1 / (2 * h * ri), 1 / h**2 + 1 / (2 * h * ri),
     np.where(J_ == 0, 2, 1) / h**2, np.full(lo.sum(), 1 / h**2), np.ones(dirich.sum())], Nr * Nz))
bnd = dirich & (R > 0)
rb, zb = R[bnd][:, None], Z[bnd][:, None]

cell = (R > 0) & (R < Rv) & (Z < Zv)               # current-carrying nodes (GS)
w_cell = h * h * np.where(Z[cell] == 0, 0.5, 1.0)
M_cell = (G(rb, zb, R[cell], Z[cell]) + G(rb, zb, R[cell], -Z[cell])) * w_cell


def gs_solve(Jc):
    """psi_plasma from J_theta on the cell nodes: Green's sum on the outer boundary, finite differences inside."""
    rhs = np.zeros((Nr, Nz)); rhs[cell] = -mu0 * R[cell] * Jc
    rhs[bnd] = M_cell @ Jc
    return lu.solve(rhs.ravel()).reshape(Nr, Nz)


def coil_psi(I_coil, N_turns):
    xg, wg = np.polynomial.legendre.leggauss(8)
    rf, zf = [a.ravel() for a in np.meshgrid((R_in_c + R_out_c + (R_out_c - R_in_c) * xg) / 2,
                                            (z_lo_c + z_hi_c + (z_hi_c - z_lo_c) * xg) / 2, indexing="ij")]
    I_fil = N_turns * I_coil * np.outer(wg, wg).ravel() / 4
    Rp = np.where(R > 0, R, h)[..., None]
    ps = np.sum(I_fil * (G(Rp, Z[..., None], rf, zf) + G(Rp, Z[..., None], rf, -zf)), axis=-1)
    ps[0] = 0.0
    return ps


psi_ext = coil_psi(BASE["I_coil"], BASE["N_turns"])


def bz(psi):
    """B_z = (1/r) dpsi/dr on the grid; on the axis 2 psi(h) / h^2."""
    Bz = np.gradient(psi, h, axis=0) / np.where(R > 0, R, 1)
    Bz[0] = 2 * psi[1] / h**2
    return Bz


# ---------------------------------------------------------------- finite volumes on the vessel nodes (particles)
nr_v, nz_v = int(np.sum(r < Rv)), int(np.sum(z < Zv))      # 32 x 48 nodes, axis and midplane included
ves = (R < Rv) & (Z < Zv)
rv, zv = r[:nr_v], z[:nz_v]
Rvn, Zvn = R[:nr_v, :nz_v], Z[:nr_v, :nz_v]
A_ax = np.where(np.arange(nr_v) == 0, h * h / 8, rv * h)      # int r dr over each radial control volume
dz_cv = np.where(np.arange(nz_v) == 0, h / 2, h)              # midplane node: half volume (symmetry plane)
Vcv = A_ax[:, None] * dz_cv[None, :]                          # int r dr dz; physical volume 4 pi Vcv (both halves)
d_rw, d_zw = Rv - rv[-1], Zv - zv[-1]                         # node-to-wall distances (0.25 and 0.27 cm)
pid = np.arange(nr_v * nz_v).reshape(nr_v, nz_v)


def on_grid(Fv, fill=0.0):
    """Vessel-node field -> whole grid, `fill` outside the vessel."""
    F = np.full((Nr, Nz), fill); F[:nr_v, :nz_v] = Fv
    return F


def _face_coef(Ua, Ub):
    """1 / log-mean of exp(U) over a face (Scharfetter-Gummel: exact for U linear between the nodes)."""
    d = Ub - Ua
    small = np.abs(d) < 1e-8
    return np.exp(-Ua) * np.where(small, 1.0 - d / 2, d / np.where(small, 1, np.expm1(d)))


def particle_eigen(U, D, wall, uB):
    """Lowest eigenpair of -div(D e^-U grad g) = nu e^-U g on the vessel, wall sink.
    Returns nu, the density shape n (max 1) and the share of the wall loss through the end walls."""
    U = U - U.min()
    cr = D * _face_coef(U[:-1], U[1:]) * ((rv[:-1] + h / 2)[:, None] * dz_cv[None, :]) / h    # radial faces
    cz = D * _face_coef(U[:, :-1], U[:, 1:]) * A_ax[:, None] / h                             # axial faces
    # wall faces: conductance 1 / (d/D + 1/u_B) per unit area (Dirichlet: u_B -> infinity)
    gw = lambda d: 1.0 / (d / D + (0.0 if wall == "dirichlet" else 1.0 / uB))
    cw_r = gw(d_rw) * np.exp(-U[-1, :]) * Rv * dz_cv
    cw_z = gw(d_zw) * np.exp(-U[:, -1]) * A_ax
    diag = np.zeros((nr_v, nz_v))
    diag[:-1] += cr; diag[1:] += cr
    diag[:, :-1] += cz; diag[:, 1:] += cz
    diag[-1, :] += cw_r; diag[:, -1] += cw_z
    A = assemble([pid[:-1], pid[1:], pid[:, :-1], pid[:, 1:], pid],
                 [pid[1:], pid[:-1], pid[:, 1:], pid[:, :-1], pid], [-cr, -cr, -cz, -cz, diag], pid.size)
    Bm = sp.diags((Vcv * np.exp(-U)).ravel()).tocsc()
    nu, vec = eigsh(A, k=1, M=Bm, sigma=0, which="LM")
    g = np.abs(vec[:, 0]).reshape(nr_v, nz_v)
    side, ends = np.sum(cw_r * g[-1, :]), np.sum(cw_z * g[:, -1])
    n = np.exp(-U) * g
    return float(nu[0]), n / n.max(), ends / (ends + side)


# ---------------------------------------------------------------- argon (Lieberman & Lichtenberg 2005, Table 3.3)
def K_iz(Te): return 2.34e-14 * Te**0.59 * np.exp(-17.44 / Te)
def K_ex(Te): return 2.48e-14 * Te**0.33 * np.exp(-12.78 / Te)
def K_el(Te):
    lt = np.log(Te)
    return 2.336e-14 * Te**1.609 * np.exp(0.0618 * lt**2 - 0.1171 * lt**3)
def E_c(Te): return 15.76 + 12.14 * K_ex(Te) / K_iz(Te) + 3 * me / M_Ar * Te * K_el(Te) / K_iz(Te)
def E_T(Te): return E_c(Te) + 2 * Te + 5.2 * Te          # eV lost per ion: collisions, electron and ion energy at the wall


def Te_from_nu(nu, n_n):
    """Te at which the ionisation frequency n_n K_iz(Te) equals nu."""
    return brentq(lambda Te: np.log(n_n * K_iz(Te)) - np.log(nu), 0.3, 60.0)


def ionisation_power(Te, n_n, n_v):
    """Power lost to the ionisation [W]: E_T e per ion, ions made at n_n K_iz n over the vessel."""
    return E_T(Te) * e * n_n * K_iz(Te) * 4 * np.pi * np.sum(n_v * Vcv)


def collisions(P, Te, n, n_n):
    """nu_en (scalar) and nu_ei (array) [1/s]."""
    if P["collisions"] == "v2":
        nu_en = n_n * 1e-19 * np.sqrt(8 * Te * e / (np.pi * me))
        lnL = 10.0
    else:
        nu_en = n_n * K_el(Te)
        lnL = np.clip(23 - np.log(np.sqrt(np.maximum(n, 1e6) * 1e-6) * Te**-1.5), 2, None)
    return nu_en, 2.91e-12 * n * lnL * Te**-1.5


# ---------------------------------------------------------------- RMF drive
def penetration(sig_slip, Bw):
    """|A_z1|^2 on the vessel nodes. (1/r)(r A')' - A/r^2 + A_zz + i mu0 sigma (w - w_e) A = 0, A = Bw r in vacuum.
    Axis A = 0, dA/dz = 0 at z = 0 and z = Z_dom, Robin A + r A_r = 2 Bw r at r = R_dom (n = 1 vacuum matching)."""
    A, rhs, _ = penetration_matrix(sig_slip, Bw)
    # complex system as a real 2x2 block system: splu on it is about 10x faster than spsolve on the complex matrix
    Big = sp.bmat([[A.real, -A.imag], [A.imag, A.real]]).tocsc()
    y = splu(Big).solve(np.concatenate([rhs.real, rhs.imag]))
    Af = np.zeros((Nr, Nz), complex); Af[1:] = (y[:rhs.size] + 1j * y[rhs.size:]).reshape(Nr - 1, Nz)
    return np.abs(Af[:nr_v, :nz_v]) ** 2


def penetration_matrix(sig_slip, Bw):
    """Matrix, right-hand side and numbering of the unknowns (r > 0 nodes) of penetration()."""
    uid = -np.ones((Nr, Nz), int); uid[1:] = np.arange((Nr - 1) * Nz).reshape(Nr - 1, Nz)   # unknowns: r > 0
    I, J = [a.ravel() for a in np.meshgrid(np.arange(1, Nr), np.arange(Nz), indexing="ij")]
    ri, me_ = r[I], uid[I, J]
    rp, rm = ri + h / 2, ri - h / 2
    diag = -(rp + rm) / (ri * h**2) - 1 / ri**2 - 2 / h**2 + 1j * mu0 * on_grid(sig_slip)[I, J]
    rhs = np.zeros(I.size, complex)
    # last node: ghost A_N = A_{N-2} + 2h (2 Bw - A_{N-1} / r) from the Robin condition
    last, inner = I == Nr - 1, I > 1                          # inner: r-1 neighbour is not the axis (A = 0)
    cg = rp[last] / (ri[last] * h**2)
    diag[last] += -cg * 2 * h / ri[last]
    rhs[last] -= cg * 2 * h * 2 * Bw
    # z neighbours with mirror ghosts at both ends
    up, dn = np.where(J == Nz - 1, Nz - 2, J + 1), np.where(J == 0, 1, J - 1)
    A = assemble([me_[~last], me_[last], me_[inner], me_, me_, me_],
                 [uid[I[~last] + 1, J[~last]], uid[I[last] - 1, J[last]], uid[I[inner] - 1, J[inner]],
                  uid[I, up], uid[I, dn], me_],
                 [rp[~last] / (ri[~last] * h**2), cg, rm[inner] / (ri[inner] * h**2),
                  np.full(I.size, 1 / h**2), np.full(I.size, 1 / h**2), diag], I.size)
    return A, rhs, uid


def rmf_drive(P, Te, n_v, we, Bw, n_n, w_rmf, psi=None):
    """Collision frequencies, conductivity sigma, |A_z|^2, the RMF torque per unit slip a = 1/2 sigma |A_z|^2 and the
    local heating of the electrons [W/m^3] (Joule in the electron frame + friction work, = a w_s w for the open current).
    psi (static field) is used by rmf = 'closed' only."""
    nu_en, nu_ei = collisions(P, Te, n_v, n_n)
    sig = n_v * e**2 / (me * (nu_en + nu_ei))
    if P["rmf"] == "closed":          # idea 6C: the n = 1 current closes inside the vessel (section 'idea 6C' below)
        cl = rmf_closed(psi, sig, nu_en + nu_ei, np.maximum(w_rmf - we, 0), Bw, P)
        # the closing currents move the dissipation away from where the torque acts: heating = local Joule + friction work
        return nu_en, nu_ei, sig, cl["A2"], cl["a"], cl["p_par"] + cl["p_perp"] + np.maximum(cl["torque"], 0) * we
    if P["rmf"] == "uniform":
        A2 = (Bw * Rvn) ** 2
    else:
        A2 = penetration(sig * np.maximum(w_rmf - we, 0), Bw)
    a = 0.5 * sig * A2
    return nu_en, nu_ei, sig, A2, a, a * np.maximum(w_rmf - we, 0) * w_rmf


def rmf_power(a, we, w_rmf):
    """Absorbed RMF power [W]: torque times slip, times omega."""
    return 4 * np.pi * np.sum(a * (w_rmf - we) * w_rmf * Vcv)


# ---------------------------------------------------------------- omega_e
def omega_of_psi(psi_v, a, b, w_rmf, nbins=40):
    """Torque balance on each flux surface: omega_e = w <a>/<a + b>, volume-weighted, in bins of equal volume."""
    o = np.argsort(psi_v, axis=None)
    ps, aa, bb, vv = (x.ravel()[o] for x in (psi_v, a, b, Vcv))
    # tent weights: each node is shared between its two nearest bins, so the bin averages change continuously when psi moves
    # (with one bin per node the Picard iteration can lock into a cycle; found by the numerical validation)
    x = np.clip((np.cumsum(vv) - vv / 2) / vv.sum() * nbins - 0.5, 0, nbins - 1)
    k = np.minimum(np.floor(x).astype(int), nbins - 2); f = x - k
    tent = lambda q: np.bincount(k, q * (1 - f), nbins) + np.bincount(k + 1, q * f, nbins)
    return tent(ps * vv) / tent(vv), w_rmf * tent(aa * vv) / tent((aa + bb) * vv)


def r_vol(psi, p):
    """Volume-equivalent radius of the flux surface psi = p inside the vessel: R_v sqrt(V(psi < p)/V_vessel).
    A flux label that works for every surface, also those that never cross the midplane inside the vessel."""
    psi_v = psi[:nr_v, :nz_v].ravel()
    o = np.argsort(psi_v)
    return Rv * np.sqrt(np.interp(p, psi_v[o], np.cumsum(Vcv.ravel()[o]) / Vcv.sum()))


def potential(psi_v, pc, wc, T):
    """U = (e/T) Int omega_e(psi) dpsi on the vessel nodes, omega_e(psi) piecewise linear through (pc, wc).
    Returns U and omega_e on the nodes."""
    pf = np.linspace(psi_v.min(), psi_v.max(), 2000)
    wf = np.interp(pf, pc, wc)
    Uf = np.concatenate([[0], np.cumsum(0.5 * (wf[1:] + wf[:-1]) * np.diff(pf))]) / T   # e/T with T in eV: 1/T
    return np.interp(psi_v, pf, Uf), np.interp(psi_v, pc, wc)


# ---------------------------------------------------------------- idea 6A: electron energy balance, Te(psi)
# Te is a flux function (conduction along B is faster than across it: chi_par / chi_perp = 1 + x_e^2 ~ 10-17), given
# on NB_E surfaces psi_j at fractions (j + 1/2) / NB_E of the particle content and piecewise linear in psi between
# them (hat functions phi_j, constant beyond the first and last surface). Galerkin form of the flux-surface-averaged energy balance, per surface j:
#     H_j = C_j(T) + W_j(T) + sum_l (K_jl + V_jl) T_l
#     H_j = int phi_j a (w - w_e) w dV                                       RMF power absorbed (all of it heats electrons)
#     C_j = e int phi_j n n_n eps_c(Te) dV,  eps_c = K_iz E_c                ionisation, excitation and elastic losses
#     W_j = e (2 + 5.2) sum_wall phi_j Te Gamma_wall dA                      energy carried to the wall (as in E_T)
#     K_jl = e int n chi_perp |grad psi|^2 phi_j' phi_l' dV,  chi_perp = (Te / (m_e nu_e)) / (1 + x_e^2)
#     V_jl: enthalpy convected across the surfaces, (5/2) e Te Gamma_psi (upwind), Gamma_psi = particles born inside
#           the surface minus those lost to the wall inside it (lagged: from the eigenproblem of the step)
# Everything except H is proportional to n_O, so Te(psi) depends only on y = P_heat / n_O (energy per particle, W m^3).
# y is the level: it is set so that the particle balance with nu_iz(x) = n_n K_iz(Te(psi(x))) has eigenvalue 1 (from
# the Rayleigh quotient of the current eigenvector). Then n_O = P_in / y (norm 'power') or P_heat = y n_O (B_w).
# The drift-diffusion keeps its form with D = mu_i T(psi) and U = Int omega_e / T dpsi + ln T (grad p includes n grad T).
NB_E = 40
G_WALL = 2.0 + 5.2                 # electron (2 Te) and ion (5.2 Te, sheath and presheath) energy per particle at the wall


def dK_rate(K, Te, b, c):
    """dK/dTe for K = A Te^b exp(-c / Te)."""
    return K * (b / Te + c / Te**2)


def eps_c(Te):
    """Collisional energy loss rate coefficient K_iz E_c [eV m^3/s] and its derivative in Te."""
    ki, kx, kl = K_iz(Te), K_ex(Te), K_el(Te)
    lt = np.log(Te)
    dkl = kl * (1.609 + 0.1236 * lt - 0.3513 * lt**2) / Te
    el = 3 * me / M_Ar
    f = 15.76 * ki + 12.14 * kx + el * Te * kl
    df = 15.76 * dK_rate(ki, Te, 0.59, 17.44) + 12.14 * dK_rate(kx, Te, 0.33, 12.78) + el * (kl + Te * dkl)
    return f, df


def te_grid(psi_v, s, nb=NB_E):
    """Surfaces psi_j at fractions (j + 1/2) / nb of the particle content int n dV (n shape s), and for each vessel node
    its interval j and weight t (hat functions, Te constant beyond the first and last surface). Every hat then holds
    ~1/nb of the electrons; a nearly empty edge layer (strong confinement at low pressure) joins the last one."""
    ps = psi_v.ravel(); o = np.argsort(ps); V = (s * Vcv).ravel()[o]
    cv = (np.cumsum(V) - V / 2) / V.sum()
    pj = np.interp((np.arange(nb) + 0.5) / nb, cv, ps[o])
    jj = np.clip(np.searchsorted(pj, psi_v, side="right") - 1, 0, nb - 2)
    t = np.clip((psi_v - pj[jj]) / (pj[jj + 1] - pj[jj]), 0, 1)
    inside = (psi_v > pj[0]) & (psi_v < pj[-1])
    Vo = Vcv.ravel()[o]
    rvol = Rv * np.sqrt(np.interp(pj, ps[o], (np.cumsum(Vo) - Vo / 2) / Vo.sum()))      # volume-equivalent radius
    return dict(pj=pj, jj=jj, t=t, nb=nb, inside=inside, rvol=rvol)


def te_nodes(eg, Tq):
    return (1 - eg["t"]) * Tq[eg["jj"]] + eg["t"] * Tq[eg["jj"] + 1]


def _hat_sum(eg, f):
    """int phi_j f over the vessel nodes (f already multiplied by the volume)."""
    return (np.bincount(eg["jj"].ravel(), ((1 - eg["t"]) * f).ravel(), eg["nb"])
            + np.bincount(eg["jj"].ravel() + 1, (eg["t"] * f).ravel(), eg["nb"]))


def _hat_mat(eg, f, grad=False):
    """sum_nodes f phi_j phi_l (grad=False) or f phi_j' phi_l' (grad=True, f already times |grad psi|^2), nb x nb."""
    nb, j, t = eg["nb"], eg["jj"].ravel(), eg["t"].ravel()
    f = f.ravel()
    if grad:
        dp = np.diff(eg["pj"])[j]
        f = np.where(eg["inside"].ravel(), f, 0.0) / dp**2
        w = [f, -f, -f, f]
    else:
        w = [f * (1 - t)**2, f * (1 - t) * t, f * t * (1 - t), f * t**2]
    ij = [(j, j), (j, j + 1), (j + 1, j), (j + 1, j + 1)]
    return sum(np.bincount(a * nb + b, ww, nb * nb) for (a, b), ww in zip(ij, w)).reshape(nb, nb)


def potential_T(psi_v, pc, wc, eg, Tq, Ti):
    """U = Int omega_e / T dpsi + ln T on the vessel nodes, T(psi) = Te(psi) + Ti."""
    pf = np.linspace(psi_v.min(), psi_v.max(), 2000)
    wf = np.interp(pf, pc, wc)
    Tf = np.interp(pf, eg["pj"], Tq) + Ti
    g = wf / Tf
    Uf = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(pf))]) + np.log(Tf)
    return np.interp(psi_v, pf, Uf), np.interp(psi_v, pc, wc)


def particle_eigen_T(U, D, nu_w, uB, wall):
    """particle_eigen with D(x), u_B(x) and the ionisation rate nu_w(x) in the source: -div(D e^-U grad g) = lam nu_w e^-U g.
    lam = 1 when ionisation balances the wall loss. Returns lam, n shape (max 1), g (same scale), wall fluxes (per unit n_max;
    'node': flux per vessel node, both halves)."""
    U = U - U.min()
    rows, cols, vals = [], [], []
    diag = np.zeros((nr_v, nz_v))
    c = 0.5 * (D[:-1] + D[1:]) * _face_coef(U[:-1], U[1:]) * ((rv[:-1] + h / 2)[:, None] * dz_cv[None, :]) / h
    rows += [pid[:-1].ravel(), pid[1:].ravel()]; cols += [pid[1:].ravel(), pid[:-1].ravel()]; vals += [-c.ravel(), -c.ravel()]
    diag[:-1] += c; diag[1:] += c
    c = 0.5 * (D[:, :-1] + D[:, 1:]) * _face_coef(U[:, :-1], U[:, 1:]) * A_ax[:, None] / h
    rows += [pid[:, :-1].ravel(), pid[:, 1:].ravel()]; cols += [pid[:, 1:].ravel(), pid[:, :-1].ravel()]; vals += [-c.ravel(), -c.ravel()]
    diag[:, :-1] += c; diag[:, 1:] += c
    gw = lambda d, Dw, ub: 1.0 / (d / Dw + (0.0 if wall == "dirichlet" else 1.0 / ub))
    cw_r = gw(d_rw, D[-1, :], uB[-1, :]) * np.exp(-U[-1, :]) * Rv * dz_cv
    cw_z = gw(d_zw, D[:, -1], uB[:, -1]) * np.exp(-U[:, -1]) * A_ax
    diag[-1, :] += cw_r; diag[:, -1] += cw_z
    rows.append(pid.ravel()); cols.append(pid.ravel()); vals.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(pid.size,) * 2)
    Bm = sp.diags((Vcv * np.exp(-U) * nu_w).ravel()).tocsc()
    lam, vec = eigsh(A, k=1, M=Bm, sigma=0, which="LM")
    g = np.abs(vec[:, 0]).reshape(nr_v, nz_v)
    n = np.exp(-U) * g
    s = n.max()
    n, g = n / s, g / s
    node = np.zeros((nr_v, nz_v))
    node[-1, :] += 4 * np.pi * cw_r * g[-1, :]; node[:, -1] += 4 * np.pi * cw_z * g[:, -1]
    flux = dict(side=4 * np.pi * np.sum(cw_r * g[-1, :]), ends=4 * np.pi * np.sum(cw_z * g[:, -1]), node=node)
    return float(lam[0]), n, g, flux


def chi_perp(psi, Tx, nu):
    """chi_perp [m^2/s] = (Te / (m_e nu_e)) / (1 + x_e^2), x_e = omega_ce / nu_e with the poloidal field; also |grad psi|^2, x_e."""
    gr, gz = [a[:nr_v, :nz_v] for a in np.gradient(psi, h)]
    gr[0], gz[:, 0] = 0.0, 0.0                                   # axis and midplane (symmetry)
    g2 = gr**2 + gz**2
    B = np.where(Rvn > 0, np.sqrt(g2) / np.where(Rvn > 0, Rvn, 1), 2 * psi[1, :nz_v] / h**2)
    xe = e * np.abs(B) / (me * nu)
    chi_par = Tx * e / (me * nu)
    return chi_par / (1 + xe**2), g2, xe, chi_par


TE_MIN = 0.1                       # floor of Te(psi) [eV]: reached only on outermost surfaces of negligible density


def energy_profile(eg, y0, Tq0, heat, mloss, wloss, Kmat, q, target):
    """Te on the surfaces psi_j and the level y = P_heat / n_O: energy balance  y h = C(T) + W(T) + K T  (per unit n_O,
    projected Newton with the floor TE_MIN, each component's step limited to 30 %) and particle balance
    sum q K_iz(Te) = target  (brentq on log y; monotonic in y)."""
    def solve_T(y):                                  # always from Tq0, so that Gp(y) is a deterministic function
        Tq = np.array(Tq0, float)
        for _ in range(200):
            Tx = te_nodes(eg, Tq)
            f, df = eps_c(Tx)
            F = y * heat - _hat_sum(eg, mloss * f + wloss * Tx) - Kmat @ Tq
            pin = (Tq <= TE_MIN) & (F < 0)
            if np.max(np.abs(F[~pin])) < 1e-13 * y:    # round-off level
                break
            Jm = _hat_mat(eg, mloss * df + wloss) + Kmat
            Jm[pin], F[pin] = 0.0, 0.0
            Jm[pin, pin] = 1.0
            dT = np.clip(np.linalg.solve(Jm, F), -0.3 * Tq, 0.3 * Tq)
            Tq = np.clip(Tq + dT, TE_MIN, 300.0)
        else:
            raise RuntimeError("energy balance: Newton did not converge")
        return Tq

    Gp = lambda ly: np.log(np.sum(q * K_iz(te_nodes(eg, solve_T(np.exp(ly)))))) - np.log(target)
    lo = hi = np.log(y0)
    glo = ghi = Gp(lo)
    for _ in range(100):
        if glo <= 0:
            break
        hi, ghi = lo, glo
        lo -= 0.3; glo = Gp(lo)
    for _ in range(100):
        if ghi >= 0:
            break
        lo, glo = hi, ghi
        hi += 0.3; ghi = Gp(hi)
    if glo > 0 or ghi < 0:
        raise RuntimeError("energy balance: no level y found")
    ly = brentq(Gp, lo, hi, xtol=1e-14, rtol=1e-14) if lo < hi else lo
    y = np.exp(ly)
    return solve_T(y), y


def energy_step(P, psi, eg, Tq, U, nu, heat_density, n_n, mu_i, y0):
    """One Picard step of idea 6A: particle eigenproblem with Te(psi), then the energy balance for the new Te(psi) and y."""
    Tx = te_nodes(eg, Tq)
    nu_w = n_n * K_iz(Tx)
    lam, s, g, flux = particle_eigen_T(U, mu_i * (Tx + P["Ti_eV"]), nu_w, np.sqrt(Tx * e / M_Ar), P["wall"])
    p_abs = heat_density * Vcv
    heat = _hat_sum(eg, p_abs) / p_abs.sum()                      # shape of the heating, sum 1
    chi, g2, xe, chi_par = chi_perp(psi, Tx, nu)
    Kmat = _hat_mat(eg, 4 * np.pi * e * s * chi * g2 * Vcv, grad=True)
    # convection: particle flow across the surface between hats j and j+1 (eigen relation: sum S = sum wall exactly)
    S_j = _hat_sum(eg, 4 * np.pi * lam * nu_w * s * Vcv)
    Gpsi = np.cumsum(S_j - _hat_sum(eg, flux["node"]))[:-1]
    Fc = 2.5 * e * Gpsi
    Vmat = np.zeros_like(Kmat)
    jf = np.arange(eg["nb"] - 1); up = np.where(Fc >= 0, jf, jf + 1)
    np.add.at(Vmat, (jf, up), Fc); np.add.at(Vmat, (jf + 1, up), -Fc)
    Kmat = Kmat + Vmat
    mloss = 4 * np.pi * e * n_n * s * Vcv
    wloss = e * G_WALL * flux["node"]
    q = s * g * Vcv                                                # Rayleigh quotient weights (n g)
    target = lam * np.sum(q * K_iz(Tx))
    Tq_new, y = energy_profile(eg, y0, Tq, heat, mloss, wloss, Kmat, q, target)
    Tn = te_nodes(eg, Tq_new)
    Kc = Kmat - Vmat
    out = dict(lam=lam, y=y, heat=heat, Tq=Tq_new, coll=_hat_sum(eg, mloss * eps_c(Tn)[0]),
               wall=_hat_sum(eg, wloss * Tn), cond=Kc @ Tq_new, conv=Vmat @ Tq_new, chi=chi, chi_par=chi_par, xe=xe,
               hat_vol=_hat_sum(eg, 4 * np.pi * Vcv), Gpsi=Gpsi,
               Q_cond=np.diff(Tq_new) * np.diag(Kc, 1), Q_conv=Fc * Tq_new[up])   # flows outward across the surfaces [W / n_O]
    return s, flux, out


def Te_eff(Tx, s, n_n):
    """Uniform Te with the same volume ionisation rate per particle (comparable to the Te of ideas 1-5)."""
    return Te_from_nu(n_n * np.sum(s * K_iz(Tx) * Vcv) / np.sum(s * Vcv), n_n)


# ---------------------------------------------------------------- the solver
def n_O_for_flux(psi_vac, psi1, psi_O, guess):
    """Peak density at which the trapped flux reaches psi_O (norm = 'phi'), psi = psi_vac + n_O psi1."""
    f = lambda x: (psi_vac + x * psi1)[cell].min() - psi_O
    hi = max(2 * guess, 1e15)
    while f(hi) > 0:
        hi *= 2
        if hi > 1e23:
            raise RuntimeError("no equilibrium with this trapped flux")
    return brentq(f, 0, hi, xtol=1e-12 * hi)


def solve(opts, start=None, maxit=4000, tol=1e-8):
    """Picard iteration on psi, Te, B_w, omega_e and n, relaxed like v2. `start`: a previous solution (continuation)."""
    P = {**BASE, **opts}
    n_n = P["p_mTorr"] * 1e-3 * 133.322 / (kB * P["T_gas"])
    mu_i = P["K0_mob"] * N0 / n_n
    w_rmf = 2 * np.pi * P["f_rmf"]
    pe = psi_ext * (P["I_coil"] * P["N_turns"]) / (BASE["I_coil"] * BASE["N_turns"])   # coil flux, linear in N I
    if start is None:
        psi, Te, Bw, nO = pe, 2.5, P["B_w"], (P["n_O"] if P["norm"] == "nO" else 1e18)
        we, s = np.full((nr_v, nz_v), 0.05 * w_rmf), np.ones((nr_v, nz_v))
    else:
        psi, Te, Bw, nO, we, s = (start[k] for k in ("psi", "Te", "B_w", "n_O", "we", "s"))
    hist, wc = defaultdict(list), None
    if P["rmf"] == "closed" and start is None:           # idea 6C: start from the solution with the open current (from
        start = solve({**opts, "rmf": "penetration"}, maxit=maxit, tol=1e-5)   # the cold start the 5 mTorr case fails)
        psi, Te, Bw, nO, we, s = (start[k] for k in ("psi", "Te", "B_w", "n_O", "we", "s"))
    # >>> idea 6A: Te on the surfaces psi_j (Tq) and the level y6 = P_heat / n_O. Without a Te(psi) start, continue from
    # the uniform-Te solution (from the cold start the Picard iteration falls into a 2-cycle)
    E6 = P["energy"] == "psi"
    if E6:
        its0 = 0
        if start is None or "Tq" not in start:
            start = solve({**opts, "energy": "uniform"}, start=start, maxit=maxit, tol=1e-5)
            psi, Te, Bw, nO, we, s = (start[k] for k in ("psi", "Te", "B_w", "n_O", "we", "s"))
            its0 = start["its"]
        Tq = np.array(start["Tq"]) if "Tq" in start else np.full(NB_E, Te)
        y6 = P_target = e6 = None
    # <<< idea 6A
    for it in range(maxit):
        T = Te + P["Ti_eV"]
        psi_v, n_v = psi[:nr_v, :nz_v], nO * s
        Tl = Te                                          # temperature of the collisions
        if E6:                                           # idea 6A: Te(psi) on the vessel nodes
            eg = te_grid(psi_v, s)
            Tl = te_nodes(eg, Tq)
        # 1. collisions and RMF: drive per unit slip a, friction per unit omega_e b
        nu_en, nu_ei, sig, A2, a, heat = rmf_drive(P, Tl, n_v, we, Bw, n_n, w_rmf, psi)
        b = me * n_v * (nu_en + nu_ei) * Rvn**2
        # 2. power balance: B_w such that the absorbed RMF power pays for the ionisation losses (half step, a ~ B_w^2)
        dB = 0.0
        if P["power_balance"]:
            P_loss = ionisation_power(Te, n_n, n_v)
            if E6 and P_target is not None:              # idea 6A: total loss of the energy balance
                P_loss = P_target
            fac = np.sqrt(P_loss / rmf_power(a, we, w_rmf))
            dB = abs(fac - 1)
            Bw *= fac**0.5
            a = a * fac
        # 3. torque balance -> omega_e(psi), over the whole plasma or on each flux surface
        if P["omega"] == "const":
            wn = w_rmf * np.sum(a * Vcv) / np.sum((a + b) * Vcv)
            pc, wc_new = np.array([psi_v.min(), psi_v.max() + 1e-12]), np.array([wn, wn])
        else:
            pc, wc_new = omega_of_psi(psi_v, a, b, w_rmf)
        q = P.get("relax_we", 0.5)                      # idea 6C: under-relaxation of omega_e (0.5 elsewhere)
        wc = wc_new if wc is None else (1 - q) * wc + q * wc_new
        if E6:                                           # idea 6A: U = Int omega_e / T dpsi + ln T
            U, we_new = potential_T(psi_v, pc, wc, eg, Tq, P["Ti_eV"])
        else:
            U, we_new = potential(psi_v, pc, wc, T)
        dwe = np.abs(we_new - we).max() / np.abs(we_new).max()
        we = we_new
        # 4. particle balance: shape of n, and Te from the ionisation frequency it needs
        if E6:                                           # >>> idea 6A: particle balance with Te(psi), energy balance
            if y6 is None:
                y6 = ionisation_power(Te, n_n, s)
            s, flux, e6 = energy_step(P, psi, eg, Tq, U, nu_en + nu_ei, heat, n_n, mu_i, y6)
            y6, wall_split = e6["y"], flux["ends"] / (flux["ends"] + flux["side"])
            dTe = np.max(np.abs(e6["Tq"] - Tq) / Tq)
            Tq = 0.5 * Tq + 0.5 * e6["Tq"]
            Te = Te_eff(te_nodes(eg, Tq), s, n_n)
        else:                                            # <<< idea 6A
            nu_iz, s, wall_split = particle_eigen(U, mu_i * T, P["wall"], np.sqrt(Te * e / M_Ar))
            Te_new = Te_from_nu(nu_iz, n_n)
            dTe = abs(Te_new - Te) / Te
            Te = 0.5 * Te + 0.5 * Te_new
        # 5. amplitude n_O (fixed, from the trapped flux or from the power) and GS
        Jshape = on_grid(-e * we * s * Rvn)                  # J_theta per unit n_O
        psi1 = gs_solve(Jshape[cell])
        if P["norm"] == "nO":
            nO = P["n_O"]
        elif P["norm"] == "phi":
            nO = n_O_for_flux(pe, psi1, -P["Phi_trap"] / (2 * np.pi), nO)
        else:
            nO = P["P_in"] / (y6 if E6 else ionisation_power(Te, n_n, s))      # idea 6A: y6 = losses per unit n_O
        if E6:
            P_target = y6 * nO
        psi_new = pe + nO * psi1
        err = np.abs(psi_new - psi).max() / np.abs(psi_new).max()
        psi = 0.7 * psi + 0.3 * psi_new
        for key, val in (("err", err), ("Te", Te), ("B_w", Bw), ("we_max", we.max() / w_rmf), ("n_O", nO),
                         ("Ip", 2 * np.sum(nO * Jshape[cell] * w_cell))):
            hist[key].append(val)
        if it > 5 and max(err, dTe, dB, dwe) < tol:
            break
    st = dict(P=P, psi=psi, psi_vac=pe, Te=Te, B_w=Bw, n_O=nO, s=s, we=we, pc=pc, wc=wc, U=U, its=it + 1, hist=hist,
              wall_split=wall_split, n_n=n_n, mu_i=mu_i, w_rmf=w_rmf, converged=it + 1 < maxit)
    if E6:                                               # idea 6A
        eg = te_grid(psi[:nr_v, :nz_v], s)
        st.update(Tq=Tq, eg=eg, Te_x=te_nodes(eg, Tq), e6=e6, y6=y6, its_uniform=its0)
    return diagnostics(st)


def equilibrium(psi, psi_vac, Jt):
    """B_z, plasma current, separatrix radius, trapped flux, B_z at the centre and its change at the Hall sensor [G]."""
    Bz, Bz_vac = bz(psi), bz(psi_vac)
    if psi[cell].min() < 0:
        mid = psi[:, 0]
        iO = mid.argmin()
        Rs, Phi = np.interp(0, mid[iO:], r[iO:]), 2 * np.pi * abs(psi[cell].min())
    else:
        Rs, Phi = np.nan, 0.0
    return dict(Bz=Bz, Ip=2 * np.sum(Jt[cell] * w_cell), Rs=Rs, Phi=Phi, Bz0=1e4 * Bz[0, 0],
                dBz_sensor=1e4 * np.interp(z_sensor, z, Bz[0] - Bz_vac[0]))


def diagnostics(st):
    """Fields, powers, particle flux and force balance of the final state."""
    P, w_rmf, n_n, we = st["P"], st["w_rmf"], st["n_n"], st["we"]
    Te, T = st["Te"], st["Te"] + P["Ti_eV"]
    n_v = st["n_O"] * st["s"]
    if "Te_x" in st:                                     # idea 6A: Te(psi) on the vessel nodes
        T = st["Te_x"] + P["Ti_eV"]
    nu_en, nu_ei, sig, A2, a, _ = rmf_drive(P, st.get("Te_x", Te), n_v, we, st["B_w"], n_n, w_rmf, st["psi"])
    nu_iz = n_n * K_iz(Te)
    # drag fraction: |J x B - grad p| / |grad p| with J x B = -e n w_e grad psi, p = n T
    gpr, gpz = np.gradient(n_v * T * e, h)
    psr, psz = np.gradient(st["psi"][:nr_v, :nz_v], h)
    jbr, jbz = -e * n_v * we * psr, -e * n_v * we * psz
    gp, drag = np.hypot(gpr, gpz), np.hypot(jbr - gpr, jbz - gpz)
    # particle flux Gamma = -D (grad n + n grad U)
    D = st["mu_i"] * T
    gnr, gnz = np.gradient(n_v, h)
    gUr, gUz = np.gradient(st["U"], h)
    Jt = on_grid(-e * n_v * we * Rvn)
    st.update(equilibrium(st["psi"], st["psi_vac"], Jt))
    st.update(n=on_grid(n_v), Jt=Jt, A2=A2, a=a, sig=sig, nu_en=nu_en, nu_ei=nu_ei, nu_iz=nu_iz, tau_p=1 / nu_iz,
              P_loss=ionisation_power(Te, n_n, n_v), P_rmf=rmf_power(a, we, w_rmf), E_T=E_T(Te), D=D,
              Gamma=(-D * (gnr + n_v * gUr), -D * (gnz + n_v * gUz)), force_mid=dict(JxB=jbr[:, 0], gradp=gpr[:, 0]),
              drag_map=drag / np.maximum(gp, 1e-30 * gp.max()), drag_frac=np.sum(drag * Vcv) / np.sum(gp * Vcv))
    if "Te_x" in st:                                     # idea 6A: losses of the energy balance, averages over n
        nbar = lambda f: np.sum(n_v * f * Vcv) / np.sum(n_v * Vcv)
        P_loss = st["n_O"] * (st["e6"]["coll"].sum() + st["e6"]["wall"].sum())
        nu_iz = nbar(n_n * K_iz(st["Te_x"]))
        st.update(P_loss=P_loss, nu_iz=nu_iz, tau_p=1 / nu_iz, nu_en=nbar(nu_en), E_T=P_loss / (e * nu_iz * np.sum(4 * np.pi * n_v * Vcv)))
    return st


def summary(st, name):
    Ts = f"{st['Te']:.2f} eV"
    if "Tq" in st:                                       # idea 6A: effective Te, then innermost and outermost surface
        Ts += f" (Te(psi) {st['Tq'][0]:.2f} core to {st['Tq'][-1]:.2f} edge, max {st['Tq'].max():.2f})"
    return (f"{name}: Te = {Ts}, n_max = {st['n_O']:.2e} m^-3, B_w = {1e4 * st['B_w']:.2f} G, "
            f"w_e/w = {st['we'].min() / st['w_rmf']:.4f}-{st['we'].max() / st['w_rmf']:.4f}, Ip = {st['Ip']:.0f} A, "
            f"Rs = {100 * st['Rs']:.1f} cm, Phi = {1e6 * st['Phi']:.1f} uWb, Bz(0,0) = {st['Bz0']:.1f} G, "
            f"dBz(sensor) = {st['dBz_sensor']:+.1f} G, P_loss = {st['P_loss']:.3g} W, P_rmf = {st['P_rmf']:.3g} W, "
            f"tau_p = {1e3 * st['tau_p']:.3f} ms, drag share of grad p = {st['drag_frac']:.2f}, iterations {st['its']}"
            + ("" if st["converged"] else " (NOT CONVERGED)"))


def continuation(cases, labels, maxit=4000):
    """Solve a sequence of option dicts, each from the previous solution; a failed case gives None and a cold start."""
    out, prev = [], None
    for o, label in zip(cases, labels):
        try:
            prev = solve(o, start=prev, maxit=maxit)
            print(summary(prev, label), flush=True)
        except Exception as ex:
            print(label, "failed:", ex, flush=True)
            prev = None
        out.append(prev)
    return out


# ---------------------------------------------------------------- v2, for comparison
def load_v2():
    """Run v2 as it is in the repository (in a scratch folder, so its PNG does not land in the repo)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show, plt.show = plt.show, lambda *a, **k: None          # v2 ends with plt.show()
    try:
        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d), contextlib.redirect_stdout(io.StringIO()):
            g = runpy.run_path(str(REPO / "v2_gs_free_boundary_omega_const.py"), run_name="__main__")
    finally:
        plt.show = show
        plt.close("all")
    s = g["start_uniform"]
    n, Jt, _ = g["fields"](s)
    return dict(psi=s["psi"], n=n, Jt=Jt, we=s["we"], n_O=n.max(), Te=g["T_eV"], B_w=g["B_w"], w_rmf=g["w_rmf"],
                **equilibrium(s["psi"], psi_ext, Jt))


# ================================================================ idea 6C: closure of the n = 1 RMF current
# rmf = 'penetration' drives J_z = sigma E_z along z and lets it stop at the end walls (div J != 0). Here an n = 1
# potential phi(r, z) e^{i(theta - w t)} closes it. In the electron frame (local slip w_s = w - w_e(psi)):
#     E = i w_s A_z z - grad phi,  grad = (d_r, i/r, d_z),   J = sigma_hat . E,
#     sigma_hat = sigma b b + sigma_perp (1 - b b) + sigma_H b x,  sigma_perp = sigma / (1 + x^2),  sigma_H = x sigma_perp,
# b = (b_r, 0, b_z) along the static field (from psi), x = e|B| / (m_e nu_e). Electrons only: the ions, held by the
# neutrals, would carry ~2 % of the perpendicular current. phi solves (Q1 finite elements, Galerkin: the discrete
# dissipation is >= 0 and equals the power taken from the RMF, also for a strongly anisotropic, tilted sigma_hat)
#     div(sigma_hat grad phi) = div(sigma_hat E_ind),  phi = 0 on the axis (n = 1) and at z = 0 (odd in z),
#     J.n = 0 at r = R_v and z = Z_v (the natural condition of the weak form).
# The closed J_z sources A_z (Coulomb gauge: lap A_z = -mu0 J_z component by component), so A_z and phi are solved
# together. The field of the closing currents J_r, J_theta (A_r, A_theta, hence an RMF B_z) is left out.
# Torque density on the electrons r <(J x B)_theta> = r <J_z B_r - J_r B_z> = Im(J_z A*) / 2, because B_r = i A / r and
# the RMF has no B_z in the A_z-only model. a = torque / w_s then replaces sigma |A|^2 / 2 in the torque and power balance.
# solve() starts 'closed' from the 'penetration' solution; IDEAS['6C'] under-relaxes omega_e (0.3: 5 mTorr cycles at 0.5).
def _csolve(M, rhs):
    """Complex sparse solve as a real 2 x 2 block system with splu (as in penetration)."""
    M = sp.csc_matrix(M)
    y = splu(sp.bmat([[M.real, -M.imag], [M.imag, M.real]]).tocsc()).solve(np.concatenate([rhs.real, rhs.imag]))
    return y[:rhs.size] + 1j * y[rhs.size:]


def bias_field(psi):
    """B_r, B_z [T] on the vessel nodes: B_r = -psi_z / r, B_z = psi_r / r (axis: B_z = 2 psi / r^2, B_r = 0)."""
    ps = psi[:nr_v + 1, :nz_v + 1]
    Br, Bz = np.zeros((nr_v, nz_v)), np.zeros((nr_v, nz_v))
    Bz[1:] = (ps[2:, :nz_v] - ps[:nr_v - 1, :nz_v]) / (2 * h) / rv[1:, None]
    Bz[0] = 2 * ps[1, :nz_v] / h**2
    Br[1:, 1:] = -(ps[1:nr_v, 2:] - ps[1:nr_v, :nz_v - 1]) / (2 * h) / rv[1:, None]
    return Br, Bz


def conductivity_tensor(sig, x, br, bz, hall=True):
    """(..., 3, 3) electron conductivity in (r, theta, z) for a static field along b = (br, 0, bz), x = w_ce / nu_e."""
    sp_, d = sig / (1 + x**2), sig * x**2 / (1 + x**2)          # perpendicular, parallel - perpendicular
    sh = sig * x / (1 + x**2) * hall
    S = np.zeros(np.shape(sig) + (3, 3))
    S[..., 0, 0], S[..., 0, 1], S[..., 0, 2] = sp_ + d * br**2, -sh * bz, d * br * bz
    S[..., 1, 0], S[..., 1, 1], S[..., 1, 2] = sh * bz, sp_, -sh * br
    S[..., 2, 0], S[..., 2, 1], S[..., 2, 2] = d * br * bz, sh * br, sp_ + d * bz**2
    return S


def closure_ops(S, ws, hh, ends="wall"):
    """Q1 finite elements for the n = 1 potential on an (nr, nz) node grid (axis i = 0, midplane j = 0, spacing hh) plus
    one node row on each wall, half a cell beyond the last nodes (the walls of the particle control volumes). S (nr, nz,
    3, 3) and ws are copied to the wall nodes; 2 x 2 Gauss points per element, weights w_q = r dr dz. Weak form of
    div J = 0, with J.n = 0 at the walls as the natural condition:
        sum_q w_q conj(grad psi) . J = 0 for every node function psi,  J = S . (E_ind - grad phi),  grad = (d_r, i/r, d_z)
    so that the discrete dissipation sum_q w_q Re(E* . S . E) is >= 0 and equals sum_q w_q w_s Im(J_z A*) exactly.
    ends = 'open': the current leaves through z = Z_wall with d phi/dz = 0 there (test of an infinitely long plasma).
    Returns sparse operators on phi and A given on the element nodes (flattened, (nr + 1) x (nz + 1)):
    K = Kp phi + Ka A (weak residual), Gauss-point fields E_c = Ep[c] phi + Ea[c] A and currents J_c = Jp[c] phi + Ja[c] A,
    and Pn: Gauss-point density -> node value (integral over the node's control volume / that volume)."""
    nr, nz = S.shape[:2]
    rn, zn = np.r_[hh * np.arange(nr), (nr - 0.5) * hh], np.r_[hh * np.arange(nz), (nz - 0.5) * hh]
    NR, NZ = nr + 1, nz + 1
    kk = np.arange(NR * NZ).reshape(NR, NZ)
    ext = lambda F: np.concatenate([F, F[-1:]], 0)[:, list(range(nz)) + [nz - 1]].reshape(NR * NZ, *F.shape[2:])
    ie, je = [a.ravel() for a in np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij")]
    dr, dz = rn[ie + 1] - rn[ie], zn[je + 1] - zn[je]
    corners = [kk[ie, je], kk[ie + 1, je], kk[ie, je + 1], kk[ie + 1, je + 1]]
    rows, cols, vN, vR, vZ, rq, wq = [], [], [], [], [], [], []
    for q, (gs, gt) in enumerate([(a_, b_) for a_ in (-1, 1) for b_ in (-1, 1)]):
        s_, t_ = 0.5 + gs / (2 * np.sqrt(3)), 0.5 + gt / (2 * np.sqrt(3))
        rr = rn[ie] + s_ * dr
        rq.append(rr); wq.append(rr * dr * dz / 4)
        for c_, N_, NR_, NZ_ in zip(corners, ((1 - s_) * (1 - t_), s_ * (1 - t_), (1 - s_) * t_, s_ * t_),
                                    (-(1 - t_), 1 - t_, -t_, t_), (-(1 - s_), -s_, 1 - s_, s_)):
            rows.append(q * ie.size + np.arange(ie.size)); cols.append(c_)
            vN.append(np.full(ie.size, N_)); vR.append(NR_ / dr); vZ.append(NZ_ / dz)
    nq = 4 * ie.size
    mk = lambda v: sp.csr_matrix((np.concatenate(v), (np.concatenate(rows), np.concatenate(cols))), shape=(nq, NR * NZ))
    Nq, Dr, Dz = mk(vN), mk(vR), mk(vZ)
    rq, W, D = np.concatenate(rq), sp.diags(np.concatenate(wq)), sp.diags
    Sq = (Nq @ ext(S).reshape(-1, 9)).reshape(nq, 3, 3)
    iws = D(1j * (Nq @ ext(ws).ravel())) @ Nq
    G = [Dr, 1j * D(1 / rq) @ Nq, Dz]
    Ep, Ea = [-g for g in G], [None, None, iws]
    Jp = [sum(D(Sq[:, c, k]) @ Ep[k] for k in range(3)) for c in range(3)]
    Ja = [D(Sq[:, c, 2]) @ iws for c in range(3)]
    Kp = sum(G[c].conj().T @ W @ Jp[c] for c in range(3))
    Ka = sum(G[c].conj().T @ W @ Ja[c] for c in range(3))
    if ends == "open":                       # minus the outflow int psi J_z r dr through z = Z_wall (d phi/dz = 0)
        it = np.arange(nr)
        for gs in (-1, 1):
            s_ = 0.5 + gs / (2 * np.sqrt(3))
            re, de = rn[it] + s_ * (rn[it + 1] - rn[it]), rn[it + 1] - rn[it]
            mke = lambda v: sp.csr_matrix((np.r_[v[0], v[1]], (np.r_[it, it], np.r_[kk[it, -1], kk[it + 1, -1]])),
                                          shape=(nr, NR * NZ))
            Ne, Dre = mke((np.full(nr, 1 - s_), np.full(nr, s_))), mke((-1 / de, 1 / de))
            Se = (Ne @ ext(S).reshape(-1, 9)).reshape(nr, 3, 3)
            Jz_p = D(Se[:, 2, 0]) @ (-Dre) + D(Se[:, 2, 1]) @ (-1j * D(1 / re) @ Ne)
            Jz_a = D(Se[:, 2, 2] * 1j * (Ne @ ext(ws).ravel())) @ Ne
            We = D(re * de / 2)
            Kp, Ka = Kp - Ne.T @ We @ Jz_p, Ka - Ne.T @ We @ Jz_a
    # Gauss points -> nodes: integral over the node's control volume (wall nodes folded into the last particle nodes)
    to_node = (np.minimum(np.arange(NR)[:, None], nr - 1) * nz + np.minimum(np.arange(NZ)[None, :], nz - 1)).ravel()
    fold = sp.csr_matrix((np.ones(NR * NZ), (to_node, np.arange(NR * NZ))), shape=(nr * nz, NR * NZ))
    vol = np.outer(np.where(np.arange(nr) == 0, hh * hh / 8, hh * hh * np.arange(nr)),
                   np.where(np.arange(nz) == 0, hh / 2, hh))
    Pn = D(1 / vol.ravel()) @ fold @ Nq.T @ W
    free = ((kk // NZ > 0) & (kk % NZ > 0)).ravel()          # axis (i = 0) and midplane (j = 0): phi = 0
    return dict(Kp=Kp.tocsr(), Ka=Ka.tocsr(), Ep=Ep, Ea=Ea, Jp=Jp, Ja=Ja, Pn=Pn.tocsr(), W=W.diagonal(), rq=rq,
                ws_q=(Nq @ ext(ws).ravel()), Sq=Sq, Nq=Nq, free=free, nodes=(rn, zn), vol=vol, shape=(nr, nz))


def closure_phi(ops, A):
    """phi on the element nodes (zero on the axis and the midplane) for a given A on the element nodes."""
    f = ops["free"]
    phi = np.zeros(f.size, complex)
    phi[f] = _csolve(ops["Kp"][f][:, f], -(ops["Ka"] @ A.ravel())[f])
    return phi


def closure_fields(ops, A, phi, br, bz):
    """Gauss-point fields and node values (vessel nodes) of the closed n = 1 current for A, phi on the element nodes:
    currents J (r, theta, z), torque density Im(J_z A*)/2, power densities of the parallel and perpendicular currents,
    the weak residual (zero) and the induced-only power w_s Im(J_z A*)/2 (equal to the dissipation, summed)."""
    a = A.ravel()
    E = [ops["Ep"][c] @ phi + (ops["Ea"][c] @ a if c == 2 else 0) for c in range(3)]
    J = [ops["Jp"][c] @ phi + ops["Ja"][c] @ a for c in range(3)]
    Aq = ops["Nq"] @ a
    nd = lambda Fq: (ops["Pn"] @ Fq).reshape(ops["shape"])
    ext = lambda F: np.concatenate([F, F[-1:]], 0)[:, list(range(F.shape[1])) + [F.shape[1] - 1]].ravel()
    brq, bzq = ops["Nq"] @ ext(br), ops["Nq"] @ ext(bz)
    Epar = brq * E[0] + bzq * E[2]
    Eperp2 = np.abs(E[0] - brq * Epar) ** 2 + np.abs(E[1]) ** 2 + np.abs(E[2] - bzq * Epar) ** 2
    sig_par = brq**2 * ops["Sq"][:, 0, 0] + 2 * brq * bzq * ops["Sq"][:, 0, 2] + bzq**2 * ops["Sq"][:, 2, 2]
    torque_q = 0.5 * np.imag(J[2] * np.conj(Aq))
    return dict(J=[nd(j) for j in J], Jq=J, Eq=E, torque=nd(torque_q), torque_q=torque_q,
                p_par=nd(0.5 * sig_par * np.abs(Epar) ** 2), p_perp=nd(0.5 * ops["Sq"][:, 1, 1] * Eperp2),
                diss_q=0.5 * np.real(sum(np.conj(E[c]) * J[c] for c in range(3))), resid=ops["Kp"] @ phi + ops["Ka"] @ a)


def _A_to_elements(uid):
    """Sparse map from the A unknowns of penetration_matrix (r > 0 nodes) to the closure element nodes; the wall nodes
    lie halfway between two grid nodes. The axis (A = 0) gives empty rows."""
    NR, NZ = nr_v + 1, nz_v + 1
    rows, cols, vals = [], [], []
    for i in range(NR):
        for j in range(NZ):
            pts = [(ii, jj) for ii in ((i,) if i < nr_v else (nr_v - 1, nr_v)) for jj in ((j,) if j < nz_v else (nz_v - 1, nz_v))]
            for ii, jj in pts:
                if ii > 0:
                    rows.append(i * NZ + j); cols.append(uid[ii, jj]); vals.append(1 / len(pts))
    return sp.csr_matrix((vals, (rows, cols)), shape=(NR * NZ, (Nr - 1) * Nz))


def penetration_closed(S, ws, Bw):
    """A_z on the whole domain and phi on the vessel, solved together (same grid and conditions for A as penetration()):
        (1/r)(r A')' - A/r^2 + A_zz + mu0 J_z = 0,   div J = 0 in the vessel,   J = sigma_hat . (i w_s A z - grad phi),
    J_z on the grid nodes: its integral over the node's control volume / that volume."""
    L, rhs, uid = penetration_matrix(0.0, Bw)
    ops = closure_ops(S, ws, h)
    f = ops["free"]
    Pi = _A_to_elements(uid)
    iv, jv = np.divmod(np.arange(nr_v * nz_v), nz_v)
    on = iv > 0                                               # vessel nodes that are A unknowns (axis: A = 0)
    Pv = sp.csr_matrix((np.ones(on.sum()), (np.flatnonzero(on), uid[iv[on], jv[on]])), shape=(iv.size, L.shape[0]))
    wref = ws.max()                                           # phi = wref u: u has the units of A
    Jz_p, Jz_a = ops["Pn"] @ ops["Jp"][2], ops["Pn"] @ ops["Ja"][2]
    srow = sp.diags(np.ones(f.sum()) / (np.abs(ops["Kp"].diagonal()[f]) * h**2))           # phi rows ~ 1 / h^2
    M = sp.bmat([[L + mu0 * Pv.T @ Jz_a @ Pi, mu0 * wref * Pv.T @ Jz_p[:, f]],
                 [srow @ ops["Ka"][f] @ Pi, wref * srow @ ops["Kp"][f][:, f]]], format="csc")
    sol = _csolve(M, np.r_[rhs, np.zeros(f.sum())])
    Au = sol[:L.shape[0]]
    Af = np.zeros((Nr, Nz), complex); Af[1:] = Au.reshape(Nr - 1, Nz)
    phi = np.zeros(f.size, complex); phi[f] = wref * sol[L.shape[0]:]
    return Af, Pi @ Au, phi, ops


def rmf_closed(psi, sig, nu, ws, Bw, P):
    """Idea 6C drive: a = torque / w_s and |A|^2 on the vessel nodes, plus the closed fields for the diagnostics.
    Options in P: closure_bias 'psi' (default: b and |B| from psi) | 'z' (b = +-z, |B| from psi); closure_hall (True);
    closure_coupled (True: A_z with the closed J_z | False: A_z of the open model, closed afterwards)."""
    Br, Bz = bias_field(psi)
    Bm = np.hypot(Br, Bz)
    br, bz = (Br / Bm, Bz / Bm) if P.get("closure_bias", "psi") == "psi" else (0 * Bm, np.sign(Bz))
    x = e * Bm / (me * nu)
    S = conductivity_tensor(sig, x, br, bz, P.get("closure_hall", True))
    wsc = np.maximum(ws, 1e-6 * ws.max())
    if P.get("closure_coupled", True):
        Af, Ae, phi, ops = penetration_closed(S, wsc, Bw)
    else:
        L, rhs, uid = penetration_matrix(sig * wsc, Bw)
        Au = _csolve(L, rhs)
        Af = np.zeros((Nr, Nz), complex); Af[1:] = Au.reshape(Nr - 1, Nz)
        ops = closure_ops(S, wsc, h)
        Ae = _A_to_elements(uid) @ Au
        phi = closure_phi(ops, Ae)
    fl = closure_fields(ops, Ae, phi, br, bz)
    # torque per unit slip for the flux-surface balance w <a>/<a + b>. The closed torque is not local in the slip: it
    # can be negative in pockets and stays finite where w_s -> 0, which lets <a + b> reach 0 (5 mTorr diverges). So
    # a >= 0 and the slip is floored at 1 % of w in the division; 'dropped' is the share of torque this leaves out.
    w = 2 * np.pi * P["f_rmf"]
    a = np.maximum(fl["torque"], 0) / np.maximum(wsc, 0.01 * w)
    dropped = 1 - np.sum(a * wsc * Vcv) / np.sum(np.abs(fl["torque"]) * Vcv)
    return dict(a=a, dropped=dropped, A2=np.abs(Af[:nr_v, :nz_v]) ** 2, A=Af, A_el=Ae, phi=phi, x=x, br=br, bz=bz,
                S=S, ops=ops, **fl)
