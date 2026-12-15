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
    norm        'nO'         fixed peak density n_O (v2's value): Phi_trap, Ip and Rs are outputs
                'phi'        fixed trapped flux Phi_trap (as v2). Has no solution once Te comes from the particle
                             balance (~1.6 eV): e-i friction then caps the current below the 22 uWb of v2
                'power'      fixed absorbed RMF power P_in: n_O is an output too
"""
import contextlib, io, os, runpy, tempfile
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
)
IDEAS = {}
IDEAS[1] = dict(BASE)
IDEAS[2] = {**IDEAS[1], "collisions": "lieberman", "wall": "bohm", "power_balance": True}
IDEAS[3] = {**IDEAS[2], "omega": "psi"}
IDEAS[4] = {**IDEAS[3], "rmf": "penetration"}
IDEAS[5] = {**IDEAS[4], "norm": "power"}

# ---------------------------------------------------------------- geometry, grid, coils (as v2)
Rv, Zv = 0.1575, 0.2377
R_in_c, R_out_c, z_lo_c, z_hi_c = 0.1560, 0.1735, 0.2422, 0.2620
h = 0.005
R_dom, Z_dom = 2 * Rv, round(2 * Zv / h) * h
Nr, Nz = round(R_dom / h) + 1, round(Z_dom / h) + 1
r, z = np.linspace(0, R_dom, Nr), np.linspace(0, Z_dom, Nz)
R, Z = np.meshgrid(r, z, indexing="ij")
Ntot, idx = Nr * Nz, np.arange(Nr * Nz).reshape(Nr, Nz)
z_sensor = 0.098                   # Hall sensor, on the axis [m]


def G(rp, zp, rc, zc):
    """Flux psi at (rp, zp) per ampere in a loop at (rc, zc)."""
    m = 4 * rp * rc / ((rp + rc) ** 2 + (zp - zc) ** 2)
    k = np.sqrt(m)
    return mu0 / (np.pi * k) * np.sqrt(rp * rc) * ((1 - m / 2) * ellipk(m) - ellipe(m))


I_, J_ = [a.ravel() for a in np.meshgrid(np.arange(1, Nr - 1), np.arange(Nz - 1), indexing="ij")]
k0, ri, lo = idx[I_, J_], r[I_], J_ > 0
rows = [k0, k0, k0, k0, k0[lo]]
cols = [k0, idx[I_ + 1, J_], idx[I_ - 1, J_], idx[I_, J_ + 1], idx[I_[lo], J_[lo] - 1]]
vals = [np.full(k0.size, -4 / h**2), 1 / h**2 - 1 / (2 * h * ri), 1 / h**2 + 1 / (2 * h * ri),
        np.where(J_ == 0, 2, 1) / h**2, np.full(lo.sum(), 1 / h**2)]
dirich = (R == 0) | (R == R_dom) | (Z == Z_dom)
rows.append(idx[dirich]); cols.append(idx[dirich]); vals.append(np.ones(dirich.sum()))
Lop = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Ntot, Ntot))
lu = splu(Lop)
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


def _face_coef(Ua, Ub):
    """1 / log-mean of exp(U) over a face (Scharfetter-Gummel: exact for U linear between the nodes)."""
    d = Ub - Ua
    small = np.abs(d) < 1e-8
    return np.exp(-Ua) * np.where(small, 1.0 - d / 2, d / np.where(small, 1, np.expm1(d)))


def particle_eigen(U, D, wall, uB):
    """Lowest eigenpair of -div(D e^-U grad g) = nu e^-U g on the vessel, wall sink. Returns nu, n shape, wall fluxes."""
    U = U - U.min()
    rows, cols, vals = [], [], []
    diag = np.zeros((nr_v, nz_v))
    # radial faces
    c = D * _face_coef(U[:-1], U[1:]) * ((rv[:-1] + h / 2)[:, None] * dz_cv[None, :]) / h
    rows += [pid[:-1].ravel(), pid[1:].ravel()]; cols += [pid[1:].ravel(), pid[:-1].ravel()]; vals += [-c.ravel(), -c.ravel()]
    diag[:-1] += c; diag[1:] += c
    # axial faces
    c = D * _face_coef(U[:, :-1], U[:, 1:]) * A_ax[:, None] / h
    rows += [pid[:, :-1].ravel(), pid[:, 1:].ravel()]; cols += [pid[:, 1:].ravel(), pid[:, :-1].ravel()]; vals += [-c.ravel(), -c.ravel()]
    diag[:, :-1] += c; diag[:, 1:] += c
    # wall faces: conductance 1 / (d/D + 1/u_B) per unit area (Dirichlet: u_B -> infinity)
    gw = lambda d: 1.0 / (d / D + (0.0 if wall == "dirichlet" else 1.0 / uB))
    cw_r = gw(d_rw) * np.exp(-U[-1, :]) * Rv * dz_cv
    cw_z = gw(d_zw) * np.exp(-U[:, -1]) * A_ax
    diag[-1, :] += cw_r; diag[:, -1] += cw_z
    rows.append(pid.ravel()); cols.append(pid.ravel()); vals.append(diag.ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(pid.size,) * 2)
    Bm = sp.diags((Vcv * np.exp(-U)).ravel()).tocsc()
    nu, vec = eigsh(A, k=1, M=Bm, sigma=0, which="LM")
    g = np.abs(vec[:, 0]).reshape(nr_v, nz_v)
    n = np.exp(-U) * g
    s = n.max()
    n, g = n / s, g / s
    flux = dict(side=4 * np.pi * np.sum(cw_r * g[-1, :]), ends=4 * np.pi * np.sum(cw_z * g[:, -1]))   # per unit n_max
    return float(nu[0]), n, flux


# ---------------------------------------------------------------- argon (Lieberman & Lichtenberg 2005, Table 3.3)
def K_iz(Te): return 2.34e-14 * Te**0.59 * np.exp(-17.44 / Te)
def K_ex(Te): return 2.48e-14 * Te**0.33 * np.exp(-12.78 / Te)
def K_el(Te):
    lt = np.log(Te)
    return 2.336e-14 * Te**1.609 * np.exp(0.0618 * lt**2 - 0.1171 * lt**3)
def E_c(Te): return 15.76 + 12.14 * K_ex(Te) / K_iz(Te) + 3 * me / M_Ar * Te * K_el(Te) / K_iz(Te)
def E_T(Te): return E_c(Te) + 2 * Te + 5.2 * Te          # eV lost per ion: collisions, electron and ion energy at the wall


def Te_from_nu(nu, n_n):
    f = lambda Te: np.log(n_n * K_iz(Te)) - np.log(nu)
    return brentq(f, 0.3, 60.0)


def collisions(P, Te, n, n_n):
    """nu_en (scalar) and nu_ei (array) [1/s]."""
    if P["collisions"] == "v2":
        nu_en = n_n * 1e-19 * np.sqrt(8 * Te * e / (np.pi * me))
        lnL = 10.0
    else:
        nu_en = n_n * K_el(Te)
        lnL = np.clip(23 - np.log(np.sqrt(np.maximum(n, 1e6) * 1e-6) * Te**-1.5), 2, None)
    return nu_en, 2.91e-12 * n * lnL * Te**-1.5


# ---------------------------------------------------------------- RMF penetration (linear skin effect, n = 1 mode)
def penetration(sig_slip, Bw):
    """|A_z1|^2 on the vessel nodes. (1/r)(r A')' - A/r^2 + A_zz + i mu0 sigma (w - w_e) A = 0, A = Bw r in vacuum.
    Axis A = 0, dA/dz = 0 at z = 0 and z = Z_dom, Robin A + r A_r = 2 Bw r at r = R_dom (n = 1 vacuum matching)."""
    S = np.zeros((Nr, Nz)); S[:nr_v, :nz_v] = sig_slip
    iu = np.arange(1, Nr)                                     # unknowns: r > 0
    uid = -np.ones((Nr, Nz), int); uid[1:] = np.arange((Nr - 1) * Nz).reshape(Nr - 1, Nz)
    I2, J2 = [a.ravel() for a in np.meshgrid(iu, np.arange(Nz), indexing="ij")]
    ri2 = r[I2]
    rp, rm = ri2 + h / 2, ri2 - h / 2
    rows, cols, vals = [], [], []
    rhs = np.zeros(I2.size, complex)
    me_ = uid[I2, J2]
    diag = -(rp + rm) / (ri2 * h**2) - 1 / ri2**2 - 2 / h**2 + 1j * mu0 * S[I2, J2]
    # r+1 neighbour (or Robin ghost at the last node)
    last = I2 == Nr - 1
    ok = ~last
    rows.append(me_[ok]); cols.append(uid[I2[ok] + 1, J2[ok]]); vals.append(rp[ok] / (ri2[ok] * h**2))
    # ghost A_N = A_{N-2} + 2h (2 Bw - A_{N-1} / r)
    cg = rp[last] / (ri2[last] * h**2)
    rows.append(me_[last]); cols.append(uid[I2[last] - 1, J2[last]]); vals.append(cg)
    diag[last] += -cg * 2 * h / ri2[last]
    rhs[last] -= cg * 2 * h * 2 * Bw
    # r-1 neighbour (axis: A = 0)
    ok = I2 > 1
    rows.append(me_[ok]); cols.append(uid[I2[ok] - 1, J2[ok]]); vals.append(rm[ok] / (ri2[ok] * h**2))
    # z neighbours with mirror ghosts at both ends
    up = np.where(J2 == Nz - 1, Nz - 2, J2 + 1); dn = np.where(J2 == 0, 1, J2 - 1)
    rows += [me_, me_]; cols += [uid[I2, up], uid[I2, dn]]; vals += [np.full(I2.size, 1 / h**2)] * 2
    rows.append(me_); cols.append(me_); vals.append(diag)
    A = sp.csc_matrix((np.concatenate(vals).astype(complex), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(I2.size,) * 2)
    sol = spsolve(A, rhs)
    Af = np.zeros((Nr, Nz), complex); Af[1:] = sol.reshape(Nr - 1, Nz)
    return np.abs(Af[:nr_v, :nz_v]) ** 2, Af


# ---------------------------------------------------------------- omega_e
def omega_of_psi(psi_v, a, b, V, w_rmf, nbins=40):
    """Torque balance on each flux surface: omega_e = w <a>/<a + b>, volume-weighted, in bins of equal volume."""
    m = V > 0
    o = np.argsort(psi_v[m]); ps, aa, bb, vv = psi_v[m][o], a[m][o], b[m][o], V[m][o]
    cv = np.cumsum(vv) / vv.sum()
    k = np.minimum((cv * nbins).astype(int), nbins - 1)
    num, den = np.bincount(k, aa * vv, nbins), np.bincount(k, (aa + bb) * vv, nbins)
    pc = np.bincount(k, ps * vv, nbins) / np.bincount(k, vv, nbins)
    return pc, w_rmf * num / den


def r_vol(psi_v, p):
    """Volume-equivalent radius of the flux surface psi = p inside the vessel: R_v sqrt(V(psi < p)/V_vessel).
    A flux label that works for every surface, also those that never cross the midplane inside the vessel."""
    ps = np.sort(psi_v.ravel()); o = np.argsort(psi_v.ravel()); cv = np.cumsum(Vcv.ravel()[o]) / Vcv.sum()
    return Rv * np.sqrt(np.interp(p, ps, cv))


def potential(psi_v, pc, wc, T):
    """U = (e/T) Int omega_e(psi) dpsi on the vessel nodes, omega_e(psi) piecewise linear through (pc, wc)."""
    pf = np.linspace(psi_v.min(), psi_v.max(), 2000)
    wf = np.interp(pf, pc, wc)
    Uf = np.concatenate([[0], np.cumsum(0.5 * (wf[1:] + wf[:-1]) * np.diff(pf))]) / T   # e/T with T in eV: 1/T
    return np.interp(psi_v, pf, Uf), np.interp(psi_v, pc, wc)


# ---------------------------------------------------------------- the solver
def solve(opts, start=None, maxit=4000, tol=1e-8, verbose=False):
    """Picard iteration. Each step: collisions -> RMF torque -> omega_e(psi) -> potential U -> particle eigenproblem
    (shape of n, Te) -> power balance (B_w) -> amplitude (Phi_trap or P_in) -> GS. Relaxed like v2."""
    P = {**BASE, **opts}
    n_n = P["p_mTorr"] * 1e-3 * 133.322 / (kB * P["T_gas"])
    mu_i = P["K0_mob"] * N0 / n_n
    w_rmf = 2 * np.pi * P["f_rmf"]
    psi_O = -P["Phi_trap"] / (2 * np.pi)
    pe = psi_ext * (P["I_coil"] * P["N_turns"]) / (BASE["I_coil"] * BASE["N_turns"])   # coil flux, linear in N I
    rv2 = Rvn**2
    if start is None:
        psi, Te, Bw, nO = pe.copy(), 2.5, P["B_w"], (P["n_O"] if P["norm"] == "nO" else 1e18)
        we, s = np.full((nr_v, nz_v), 0.05 * w_rmf), np.ones((nr_v, nz_v))
    else:
        psi, Te, Bw, nO = start["psi"].copy(), start["Te"], start["B_w"], start["n_O"]
        we, s = start["we"].copy(), start["s"].copy()
    hist = {k: [] for k in ("err", "Te", "B_w", "we_min", "we_max", "n_O", "Ip")}
    pc = wc = None
    for it in range(maxit):
        T = Te + P["Ti_eV"]
        psi_v = psi[:nr_v, :nz_v]
        n_v = nO * s
        nu_en, nu_ei = collisions(P, Te, n_v, n_n)
        nu = nu_en + nu_ei
        sig = n_v * e**2 / (me * nu)
        if P["rmf"] == "uniform":
            A2 = (Bw * Rvn) ** 2
        else:
            A2, _ = penetration(sig * np.maximum(w_rmf - we, 0), Bw)
        a, b = 0.5 * sig * A2, me * n_v * nu * rv2
        # power balance on the current state: B_w such that the absorbed RMF power pays for the ionisation losses
        dB = 0.0
        if P["power_balance"]:
            P_loss = E_T(Te) * e * n_n * K_iz(Te) * 4 * np.pi * np.sum(n_v * Vcv)
            P_rmf = 4 * np.pi * np.sum(a * (w_rmf - we) * w_rmf * Vcv)
            fac = np.sqrt(P_loss / P_rmf)
            dB = abs(fac - 1)
            Bw *= fac**0.5
            a = a * fac                                  # a ~ B_w^2: half step applied
        if P["omega"] == "const":
            wn = w_rmf * np.sum(a * Vcv) / np.sum((a + b) * Vcv)
            pc_new, wc_new = np.array([psi_v.min(), psi_v.max() + 1e-12]), np.array([wn, wn])
        else:
            pc_new, wc_new = omega_of_psi(psi_v, a, b, Vcv, w_rmf)
        wc = wc_new if wc is None else 0.5 * wc + 0.5 * wc_new
        pc = pc_new
        U, we_new = potential(psi_v, pc, wc, T)
        dwe = np.abs(we_new - we).max() / np.abs(we_new).max()
        we = we_new
        nu_req, s, flux = particle_eigen(U, mu_i * T, P["wall"], np.sqrt(Te * e / M_Ar))
        Te_new = Te_from_nu(nu_req, n_n)
        dTe = abs(Te_new - Te) / Te
        Te = 0.5 * Te + 0.5 * Te_new
        # amplitude and GS
        Jshape = np.zeros((Nr, Nz)); Jshape[:nr_v, :nz_v] = -e * we * s * Rvn
        psi1 = gs_solve(Jshape[cell])
        if P["norm"] == "phi":
            f = lambda x: (pe + x * psi1)[cell].min() - psi_O
            hi = max(2 * nO, 1e15)
            while f(hi) > 0:
                hi *= 2
                if hi > 1e23:
                    raise RuntimeError("no equilibrium with this trapped flux")
            nO_new = brentq(f, 0, hi, xtol=1e-12 * hi)
        elif P["norm"] == "nO":
            nO_new = P["n_O"]
        else:
            nO_new = P["P_in"] / (E_T(Te) * e * n_n * K_iz(Te) * 4 * np.pi * np.sum(s * Vcv))
        nO = nO_new
        psi_new = pe + nO * psi1
        err = np.abs(psi_new - psi).max() / np.abs(psi_new).max()
        psi = 0.7 * psi + 0.3 * psi_new
        Ip = 2 * np.sum(nO * Jshape[cell] * w_cell)
        for k_, v_ in zip(hist, (err, Te, Bw, we.min() / w_rmf, we.max() / w_rmf, nO, Ip)):
            hist[k_].append(v_)
        if verbose and it % 100 == 0:
            print(f"  it {it}: err {err:.1e} dTe {dTe:.1e} dB {dB:.1e} dwe {dwe:.1e} | Te {Te:.3f} eV, "
                  f"B_w {1e4 * Bw:.3f} G, w_e/w {we.min() / w_rmf:.4f}-{we.max() / w_rmf:.4f}, n_O {nO:.3e}, Ip {Ip:.1f} A")
        if it > 5 and max(err, dTe, dB, dwe) < tol:
            break
    st = dict(P=P, psi=psi, psi_vac=pe, Te=Te, B_w=Bw, n_O=nO, s=s, we=we, pc=pc, wc=wc, U=U, its=it + 1, hist=hist,
              nu_req=nu_req, flux=flux, n_n=n_n, mu_i=mu_i, w_rmf=w_rmf, converged=it + 1 < maxit)
    return diagnostics(st)


def diagnostics(st):
    P, psi, w_rmf, n_n = st["P"], st["psi"], st["w_rmf"], st["n_n"]
    Te, T = st["Te"], st["Te"] + P["Ti_eV"]
    n_v = st["n_O"] * st["s"]
    n = np.zeros((Nr, Nz)); n[:nr_v, :nz_v] = n_v
    we = np.zeros((Nr, Nz)); we[:nr_v, :nz_v] = st["we"]
    Jt = -e * n * we * R
    Bz = np.gradient(psi, h, axis=0) / np.where(R > 0, R, 1); Bz[0] = 2 * psi[1] / h**2
    nu_en, nu_ei = collisions(P, Te, n_v, n_n)
    sig = n_v * e**2 / (me * (nu_en + nu_ei))
    if P["rmf"] == "uniform":
        A2 = (st["B_w"] * Rvn) ** 2
    else:
        A2, _ = penetration(sig * np.maximum(w_rmf - st["we"], 0), st["B_w"])
    a = 0.5 * sig * A2
    nu_iz = n_n * K_iz(Te)
    N = 4 * np.pi * np.sum(n_v * Vcv)
    P_loss = E_T(Te) * e * nu_iz * N
    P_rmf = 4 * np.pi * np.sum(a * (w_rmf - st["we"]) * w_rmf * Vcv)
    P_fric = 4 * np.pi * np.sum(me * n_v * (nu_en + nu_ei) * (st["we"] * Rvn) ** 2 * Vcv)
    # drag fraction: |J x B - grad p| / |grad p| with J x B = -e n w_e grad psi, p = n T
    gpr, gpz = np.gradient(n_v * T * e, h)
    psr, psz = np.gradient(psi[:nr_v, :nz_v], h)
    jbr, jbz = -e * n_v * st["we"] * psr, -e * n_v * st["we"] * psz
    gp = np.hypot(gpr, gpz)
    drag = np.hypot(jbr - gpr, jbz - gpz)
    mid = psi[:, 0]
    if psi[cell].min() < 0:
        iO = mid.argmin()
        Rs = np.interp(0, mid[iO:], r[iO:])
        Phi = 2 * np.pi * abs(psi[cell].min())
        RO = r[iO]
    else:
        Rs, Phi, RO = np.nan, 0.0, np.nan
    Bz_ax = 2 * psi[1] / h**2
    Bz_ax_vac = 2 * st["psi_vac"][1] / h**2
    D = st["mu_i"] * T
    gnr, gnz = np.gradient(n_v, h)
    gUr, gUz = np.gradient(st["U"], h)
    st["Gamma"] = (-D * (gnr + n_v * gUr), -D * (gnz + n_v * gUz))
    st["force_mid"] = dict(JxB=jbr[:, 0], gradp=gpr[:, 0])
    st.update(n=n, Jt=Jt, Bz=Bz, A2=A2, a=a, sig=sig, nu_en=nu_en, nu_ei=nu_ei, nu_iz=nu_iz, N=N,
              Ip=2 * np.sum(Jt[cell] * w_cell), Rs=Rs, RO=RO, Phi=Phi, P_loss=P_loss, P_rmf=P_rmf, P_fric=P_fric,
              tau_p=1 / nu_iz, drag_map=drag / np.maximum(gp, 1e-30 * gp.max()),
              drag_frac=np.sum(drag * Vcv) / np.sum(gp * Vcv), E_T=E_T(Te), D=st["mu_i"] * T,
              dBz_sensor=1e4 * np.interp(z_sensor, z, Bz_ax - Bz_ax_vac), Bz0=1e4 * Bz[0, 0],
              gamma_en=e * st["B_w"] / (me * nu_en), wall_split=st["flux"]["ends"] / (st["flux"]["ends"] + st["flux"]["side"]))
    return st


def summary(st, name):
    return (f"{name}: Te = {st['Te']:.2f} eV, n_max = {st['n_O']:.2e} m^-3, B_w = {1e4 * st['B_w']:.2f} G, "
            f"w_e/w = {st['we'].min() / st['w_rmf']:.4f}-{st['we'].max() / st['w_rmf']:.4f}, Ip = {st['Ip']:.0f} A, "
            f"Rs = {100 * st['Rs']:.1f} cm, Phi = {1e6 * st['Phi']:.1f} uWb, Bz(0,0) = {st['Bz0']:.1f} G, "
            f"dBz(sensor) = {st['dBz_sensor']:+.1f} G, P_loss = {st['P_loss']:.3g} W, P_rmf = {st['P_rmf']:.3g} W, "
            f"tau_p = {1e3 * st['tau_p']:.3f} ms, drag share of grad p = {st['drag_frac']:.2f}, iterations {st['its']}"
            + ("" if st["converged"] else " (NOT CONVERGED)"))


# ---------------------------------------------------------------- v2, for comparison
def load_v2():
    """Run v2 as it is in the repository (in a scratch folder, so its PNG does not land in the repo)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = plt.show
    plt.show = lambda *a, **k: None
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        os.chdir(d)
        try:
            g = runpy.run_path(str(REPO / "v2_gs_free_boundary_omega_const.py"), run_name="__main__")
        finally:
            os.chdir(cwd)
            plt.show = show
            plt.close("all")
    s = g["start_uniform"]
    n, Jt, Bz = g["fields"](s)
    ps = s["psi"]; mid = ps[:, 0]; iO = mid.argmin()
    Bz_ax = 2 * ps[1] / h**2
    return dict(psi=ps, n=n, Jt=Jt, Bz=Bz, we=s["we"], Ip=2 * np.sum(Jt[cell] * w_cell), Rs=np.interp(0, mid[iO:], r[iO:]),
                Phi=2 * np.pi * abs(ps.min()), n_O=n.max(), Te=g["T_eV"], B_w=g["B_w"], Bz0=1e4 * Bz[0, 0],
                dBz_sensor=1e4 * np.interp(z_sensor, z, Bz_ax - 2 * psi_ext[1] / h**2), w_rmf=g["w_rmf"])
