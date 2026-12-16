"""Time-dependent RMF penetration (idea 7), ported from NumericalRMF (jtpaquet/numericalrmf, rmf_solver.py, commit c2af7f6).

NumericalRMF integrates Milroy's fixed-ion model (Phys. Plasmas 6, 2771 (1999), Sec. III.A): an infinite plasma column, ions
at rest, massless electrons, Ohm's law E + v_e x B = eta J with the Hall term, the n = 1 RMF vector potential A_z1 and the
n = 0 axial field B_z. Here the same equations are written in physical units and with radial profiles, so the plasma
can be the one v3 idea 5 computes: n(r) from the particle and power balance, eta(r) = m_e (nu_en + nu_ei(r)) / (n e^2).
Variables: r^ = r/R, tau = omega t, a = A_z1/R [T], B = B_z (plasma part; the uniform bias drops out of the 1D model):
    da/dtau = D(r) L[a] - i H(r) B' a / r                         D = eta/(mu0 omega R^2), H = 1/(mu0 e n omega R^2)
    dB/dtau = (1/r) d/dr [ D r B' + 2 H Im(L[a] conj(a)) ]        L[a] = d/dr[(1/r) d/dr (r a)]
    a(0) = 0, a + a' = B_w e^{-i tau} at r = 1 (vacuum n = 1 field: a = B_w r / 2), B'(0) = 0, B(1) = 0.
With uniform n and eta this is NumericalRMF's pair with lambda^2 = 1/(2D) and gamma = e B_w / (m_e nu_e); test_against_numericalrmf
checks it. Same discretisation: flux-form L[a] (2nd order at the axis), ghost node for the Robin condition, finite volumes for B,
explicit Heun steps.
"""
import numpy as np
import v3_core as c
try:
    from numba import njit                     # pip install numba: about 50x faster; the pure-numpy fallback is fine for tests
except ImportError:
    njit = lambda f: f

TWO_PI = 2 * np.pi


@njit
def _rhs(a, B, tau, r, rh, V, D, H, Dh, Hh, Bw, dr, ra, rB):
    N = a.shape[0]
    ag = a[N - 2] + 2 * dr * (Bw * np.exp(-1j * tau) - a[N - 1])         # ghost node at r = 1 + dr (a + a' = B_w e^{-i tau})
    wf = np.empty(N, np.complex128)                                       # (1/r) d(r a)/dr on the faces, wf[N-1] at r = 1 + dr/2
    for i in range(N - 1):
        wf[i] = (r[i + 1] * a[i + 1] - r[i] * a[i]) / (rh[i] * dr)
    wf[N - 1] = ((1 + dr) * ag - r[N - 1] * a[N - 1]) / ((1 + dr / 2) * dr)
    L = np.zeros(N, np.complex128)
    for i in range(1, N):
        L[i] = (wf[i] - wf[i - 1]) / dr
    P = np.empty(N)
    for i in range(N):
        P[i] = (L[i] * np.conj(a[i])).imag
    ra[0] = 0
    for i in range(1, N):
        dB = (B[i + 1] - B[i - 1]) / (2 * dr) if i < N - 1 else (3 * B[N - 1] - 4 * B[N - 2] + B[N - 3]) / (2 * dr)
        ra[i] = D[i] * L[i] - 1j * H[i] * dB * a[i] / r[i]
    Fm = 0.0
    for i in range(N - 1):
        Ph = P[1] / 4 if i == 0 else (P[i] + P[i + 1]) / 2                # P ~ r^2 at the axis
        F = Dh[i] * rh[i] * (B[i + 1] - B[i]) / dr + 2 * Hh[i] * Ph
        rB[i] = (F - Fm) / V[i]
        Fm = F
    rB[N - 1] = 0


@njit
def _advance(a, B, tau, tau_end, dt, r, rh, V, D, H, Dh, Hh, Bw, dr):
    """Heun steps from tau to tau_end (the last step shortened to land on tau_end)."""
    N = a.shape[0]
    a1, b1 = np.empty(N, np.complex128), np.empty(N)
    a2, b2 = np.empty(N, np.complex128), np.empty(N)
    while tau < tau_end - 1e-12:
        h = min(dt, tau_end - tau)
        _rhs(a, B, tau, r, rh, V, D, H, Dh, Hh, Bw, dr, a1, b1)
        As, Bs = a + h * a1, B + h * b1
        As[0] = 0; Bs[N - 1] = 0
        _rhs(As, Bs, tau + h, r, rh, V, D, H, Dh, Hh, Bw, dr, a2, b2)
        for i in range(N):
            a[i] += h / 2 * (a1[i] + a2[i]); B[i] += h / 2 * (b1[i] + b2[i])
        a[0] = 0; B[N - 1] = 0
        tau += h
    return tau


class RMFColumn:
    def __init__(self, n, nu_e, B_w, w_rmf, R=c.Rv, Nr=64):
        """n, nu_e: arrays on Nr uniform nodes from the axis to the wall (r/R = 0..1), or scalars."""
        self.Nr, self.dr, self.R, self.B_w, self.w = Nr, 1 / (Nr - 1), R, B_w, w_rmf
        self.r = np.linspace(0, 1, Nr)
        self.rh = self.r[:-1] + self.dr / 2
        self.V = self.r * self.dr; self.V[0] = self.dr**2 / 8
        n, nu_e = np.broadcast_to(n, (Nr,)).astype(float), np.broadcast_to(nu_e, (Nr,)).astype(float)
        eta = c.me * nu_e / (n * c.e**2)
        self.n, self.eta = n, eta
        self.D = eta / (c.mu0 * w_rmf * R**2)
        self.H = 1 / (c.mu0 * c.e * n * w_rmf * R**2)
        self.Dh, self.Hh = (self.D[1:] + self.D[:-1]) / 2, (self.H[1:] + self.H[:-1]) / 2
        self.a = np.zeros(Nr, complex)
        self.B = np.zeros(Nr)
        self.tau = 0.0

    def advance(self, tau_end, dt):
        self.tau = _advance(self.a, self.B, self.tau, tau_end, dt, self.r, self.rh, self.V, self.D, self.H, self.Dh, self.Hh,
                            self.B_w, self.dr)

    def stable_dt(self):
        """Explicit limit from the diffusion and the Hall (whistler) terms, with margin; NumericalRMF used 0.002 at lambda = 11."""
        Bscale = max(np.abs(self.B).max(), self.B_w)
        return min(0.002, 0.3 * self.dr**2 / self.D.max(), 0.3 * self.dr**2 / (self.H.max() * Bscale + 1e-30))

    # diagnostics (physical units)
    def J_theta(self, B):
        """J_theta(r) [A/m^2] = -(1/mu0) dB_z/dr for a plasma B_z profile B."""
        return -np.gradient(B, self.dr) / (c.mu0 * self.R)

    def B_perp(self, a):
        """|B_r|/B_w and |B_theta|/B_w of the RMF for a profile a (2|a|/r and 2|a'|)."""
        da = np.gradient(a, self.dr)
        with np.errstate(invalid="ignore", divide="ignore"):
            Br = 2 * np.abs(a) / self.r
        Br[0] = 2 * abs(da[0])
        return Br / self.B_w, 2 * np.abs(da) / self.B_w

    def alpha(self, B):
        """Driven current / current of electrons rotating with the RMF (Milroy's alpha), with the density on the axis."""
        return np.abs(B[..., -1] - B[..., 0]) / (c.mu0 * self.n[0] * c.e * self.w * self.R**2 / 2)

    def run(self, periods, frames_per_period=20, dt=None):
        """Integrate; return times (RMF periods) and, per frame, a (complex) and the plasma B_z. The sign of B_z is chosen so
        that the driven current opposes the bias (B_z lower on the axis): that is the RMF handedness that makes an FRC, and in
        this 1D model nothing else depends on it."""
        nframe = int(round(periods * frames_per_period))
        t_out = np.arange(nframe + 1) / frames_per_period
        out_a, out_B = [self.a.copy()], [self.B.copy()]
        for k in range(1, nframe + 1):
            self.advance(TWO_PI * t_out[k], dt or self.stable_dt())
            if not np.all(np.isfinite(self.B)):
                raise FloatingPointError(f"unstable at t = {t_out[k]:.2f} periods; use a smaller dt")
            out_a.append(self.a.copy()); out_B.append(self.B.copy())
        B = np.array(out_B)
        self.sign = -1.0 if B[-1, 0] > 0 else 1.0
        return t_out, np.array(out_a), self.sign * B


def test_against_numericalrmf(path="/home/user/jtpaquet/numericalrmf", lam=11.07, gam=16.6, periods=40):
    """Uniform plasma: compare alpha(t) with NumericalRMF's own solver (Milroy's reference case)."""
    import sys
    sys.path.insert(0, path)
    from rmf_solver import RMFPenetration
    ref = RMFPenetration(Nr=64, lam=lam, gam=gam)
    t_ref, al_ref, _ = ref.run(n_periods=periods, dt=0.002)
    # pick physical numbers with the same lambda and gamma
    n0, w, R = 1e19, 2 * np.pi * 249.3e3, c.Rv
    eta = c.mu0 * w * R**2 / (2 * lam**2)
    nu = eta * n0 * c.e**2 / c.me
    Bw = gam * c.me * nu / c.e
    col = RMFColumn(n0, nu, Bw, w, R)
    t, _, B = col.run(periods, frames_per_period=1, dt=0.002)
    al = np.abs(B[:, -1] - B[:, 0]) / (c.mu0 * n0 * c.e * w * R**2 / 2)
    return t_ref, al_ref, t[1:], al[1:]


# ---------------------------------------------------------------- coupling to the v3 equilibrium (idea 7)
def column_from_state(st, B_w, Nr=64):
    """1D plasma column with the midplane density and the Te of a converged v3 state (idea 5): eta(r) from nu_en + nu_ei(n(r))."""
    rr = np.linspace(0, 1, Nr) * c.Rv
    n1 = np.interp(rr, c.rv, st["n"][:c.nr_v, 0])
    nu_en, nu_ei = c.collisions(st["P"], st["Te"], n1, st["n_n"])
    return RMFColumn(n1, nu_en + nu_ei, B_w, st["w_rmf"], Nr=Nr)


def to_2d(st, col, B):
    """Field of the RMF-driven current in the real geometry. J_theta(r) = -e n omega_e r comes from the column; at each r it is
    spread along z with the axial shape of the state's density (same omega_e(r) at every z). Ampere's law with the coils
    (gs_solve) then gives psi: the field of the driven current, not a new force balance."""
    n_v = st["n"][:c.nr_v, :c.nz_v]
    J1 = np.interp(c.rv, col.r * col.R, col.J_theta(B))
    Jt = c.on_grid(J1[:, None] * n_v / np.maximum(n_v[:, :1], 1e-30))
    psi = st["psi_vac"] + c.gs_solve(Jt[c.cell])
    out = c.equilibrium(psi, st["psi_vac"], Jt)
    # RMF power in steady state = omega x torque = omega x friction torque = omega Int m_e nu_e n omega_e r^2 dV
    nu_en, nu_ei = c.collisions(st["P"], st["Te"], n_v, st["n_n"])
    out["P_abs"] = 4 * np.pi * col.w * np.sum(c.me * (nu_en + nu_ei) * (-Jt[:c.nr_v, :c.nz_v]) * c.Rvn / c.e * c.Vcv)
    out.update(psi=psi, Jt=Jt)
    return out


def omega_ratio(col, B):
    """omega_e/omega(r) of the column: J = -e n omega_e r."""
    with np.errstate(invalid="ignore", divide="ignore"):
        w = -col.J_theta(B) / (c.e * col.n * col.r * col.R) / col.w
    w[0] = w[1]
    return w


def rmf_lines(col, a, tau, rmax=1.6, n=120):
    """Flux function of the RMF in the x-y plane, in the frame rotating with it: Re[a(r) e^{i(theta + tau)}], with the vacuum
    solution a = alpha r + beta / r outside the plasma (alpha = B_w e^{-i tau} / 2, beta from a(1))."""
    rp, th = np.linspace(0, rmax, n), np.linspace(0, 2 * np.pi, 2 * n)
    al = col.B_w * np.exp(-1j * tau) / 2
    ai = np.interp(rp, col.r, a.real) + 1j * np.interp(rp, col.r, a.imag)
    out = rp > 1
    ai[out] = al * rp[out] + (a[-1] - al) / rp[out]
    F = np.real(ai[None, :] * np.exp(1j * (th[:, None] + tau)))
    Rm, Tm = np.meshgrid(rp, th)
    return Rm * np.cos(Tm), Rm * np.sin(Tm), F
