# Q-REX free-boundary Grad–Shafranov equilibrium (PHYS 994)

**Summary.** Three small Python solvers for the axisymmetric equilibrium of the RMF-driven FRC in Q-REX. They add what the RMF penetration model lacks: the bias field and the real coil and vessel geometry. Each script runs in about 2 s on a laptop and draws one figure.

| File | What it does |
|---|---|
| `v0_gs_free_boundary_min.py` | Barebones. Uniform bias field and a rigid rotor (ωe = ω_RMF). One map and the midplane profiles. |
| `v1_gs_free_boundary_min.py` | Real bias coils. Rigid rotor and Solov'ev side by side, with 1-D cuts and the force-balance residual. |
| `v2_gs_free_boundary_omega_const.py` | Constant ωe set by the RMF torque balance (B_ω is an input). Run from two starting states (uniform n, and v1) to check that the solution is unique. |

Run with `python vN_....py`. Needs numpy, scipy and matplotlib.

---

## 1. Project

**Problem.** The RMF penetration model gives the RMF fields and the driven current, but it does not include the DC bias field, so it cannot predict the field reversal or how the FRC depends on the bias. This project solves for the poloidal equilibrium of the plasma in the measured coil field, inside the glass vessel and with no flux conserver.

**Goals**
1. Find the equilibrium flux ψ(r, z), the separatrix and the profiles of n, Bz and Jθ for Q-REX conditions.
2. Close the model with physics (torque balance, then particle and power balance) rather than free profile parameters.
3. Compare with the measurements: the hs_y field change (about +45 G in shot 4931), flux loops and photos of the discharge.
4. Judge whether the Solov'ev and rigid-rotor simplifications are justified for Q-REX.

## 2. Model

**Equation.** With ψ = r A_θ, Bz = (1/r) ∂ψ/∂r and Br = −(1/r) ∂ψ/∂z:

  Δ*ψ = r ∂r(r⁻¹ ∂rψ) + ∂z²ψ = −μ₀ r Jθ

**Closure (rigid rotor).** Ions at rest, isothermal T = Te + Ti, no inertia:
- Jθ = −e n ωe r (electron rotation) and Jθ = r p′(ψ) (force balance), with p = nT.
- So T n′(ψ) = −e ωe n, which gives n = n_O exp(−λ(ψ − ψ_O)) with λ = e ωe / T (a Boltzmann factor).
- Solov'ev (Petrov) instead takes p linear in ψ inside the separatrix and zero outside. It is the small-λ limit of the rigid rotor.

**Torque balance (v2).** RMF torque on the electrons, as an induction-motor drag at the slip ω − ωe, equals the friction with ions and neutrals:

  ½ σ B_ω² (ω − ωe) r = m_e n ν_e ωe r,  σ = n e² / (m_e ν_e),  ν_e = ν_ei + ν_en

Locally this gives ωe/ω = (γ²/2) / (1 + γ²/2) with γ = e B_ω / (m_e ν_e) (Milroy's γ). v2 integrates it over the whole plasma to get one value of ωe. v0 and v1 are the γ → ∞ limit.

**Numerics**
- **Grid:** uniform, h = 0.5 cm, on the half domain 0 ≤ r ≤ 31.5 cm, 0 ≤ z ≤ 47.5 cm. That is twice the vessel size, with 64 × 96 nodes.
- **Discretisation:** second-order finite differences, with the sparse LU factorised once.
- **Boundary conditions:** ψ = 0 on the axis and ∂ψ/∂z = 0 at the midplane (up–down symmetry). On the outer edge, ψ comes from a Green's-function sum over all currents (free boundary, see the appendix).
- **Coils:** each coil is a rectangle with uniform current density, solved exactly like the plasma. The current is scaled to give B₀ at the centre.
- **Iteration:** Picard iteration under-relaxed by 0.3. At each step the amplitude is fixed by the O-point flux ψ_O, equivalently the trapped flux Φ_trap = 2π|ψ_O|. Fixing Ip instead fails, because Ip(plasma strength) has a fold.
- **Convergence check:** the force-balance residual |J × B − ∇p| / |∇p|, with J taken from Ampère's law. It reaches about 10⁻⁸.

**Geometry** (from jtpaquet/FRCvisualization and the DC characterisation)
- **Vessel:** 315.0 mm diameter by 475.4 mm tall. Plasma is allowed only inside it.
- **Bias coils:** 150 turns each, a bundle of about 1.7 × 1.2 cm, mean radius 16 cm, centred at z = ±25 cm.
  - These were fitted to the on-axis DC profile measured at 12 V: 4.0 G at the centre and peaks at ±25 cm, to 0.06 G rms.
  - The repo's 12.5 cm radius at ±28.27 cm gives too strong a mirror.
- **Coil current:** 12 V gives 2.16 A, which implies 5.9 Ω in total. Five batteries give 8–11 A, or 15–20 G at the centre.

**Inputs and placeholders**

| Input | Value | Status |
|---|---|---|
| B₀ (centre) | 20 G | from battery scaling. The Hall sensor (24.4 G) is on the axis, about 7–12 cm off the midplane |
| T = Te + Ti | 5 eV | placeholder. Sustaining argon ionisation needs Te ≈ 2–4 eV |
| f_RMF | 249.3 kHz | measured |
| B_ω | 5 G | placeholder (needs absolute b-dot calibration) |
| Fill pressure | 50 mTorr Ar (n_n = 1.6 × 10²¹ m⁻³) | measured |
| σ_en | 10⁻¹⁹ m² | estimate for a few eV |
| Φ_trap | 22 µWb | free parameter (v1 and v2). Should become an output |

## 3. Current results (B₀ = 20 G, T = 5 eV)

| | v0 (uniform bias) | v1 rigid rotor | v1 Solov'ev | v2 (B_ω = 5 G) |
|---|---|---|---|---|
| ωe/ω_RMF | 1 | 1 | – | 0.045 |
| Ip | −974 A | −685 A | −615 A | −1188 A |
| Rs | 10.5 cm | 11.3 cm | 10.2 cm | 15.2 cm (at the wall) |
| Bz(0, 0) | −20.3 G | −16.6 G | −26.9 G | −11.6 G |
| n_max | 4.6 × 10¹⁸ m⁻³ | 4.9 × 10¹⁸ m⁻³ | 5.5 × 10¹⁸ m⁻³ | 2.2 × 10¹⁹ m⁻³ |

**Findings**
- **Shape and size:** the coils, not the pressure profile, mostly set the separatrix shape. For a separatrix at the wall, as in Jones's Fig. 5, the trapped flux must be about 10 µWb per radian.
- **Rotation:** at 50 mTorr, electron–neutral friction dominates, at 84% of the friction in v2. With γ ≈ 0.3 the electrons rotate at only about 5% of ω_RMF, the density is nearly flat, and the FRC fills the vessel.
- **Density is too high:** v2's density conflicts with the power budget. Holding 2 × 10¹⁹ m⁻³ against ambipolar losses (about 0.4 ms) would need about 30 kW, and there is at most 0.6 kW. This points to n ≈ 10¹⁷–10¹⁸ m⁻³, and so to a larger B_ω or a faster ωe.
- **Reversed bias (shot 4930):** no confined equilibrium exists. J × B pushes outward, and the rigid-rotor model puts all the plasma at the vessel corners. Getting a physical answer needs particle balance. This script was dropped.
- **Central rod (25 mm):** only about a 2% effect on Ip and Bz in this model. A limiter condition would capture the real loss to the rod.

## 4. Roadmap and priorities

| Priority | Version | Content |
|---|---|---|
| 1 | **v3** | ωe(ψ) from the flux-surface-averaged torque balance (a draft exists). Couple to B_ω(r, z) from the RMF penetration solver, so ωe varies with ψ. Add a fixed-n_O option so that Ip, Φ_trap and Rs become outputs and the B_ω/B₀ ratio matters. |
| 2 | **v4** | Ion rotation (Case A): p(ψ, r) = p₀(ψ) exp[mᵢ ωᵢ² (r² − r₀²) / 2T]. ωᵢ comes from IDS, or a scan. |
| 3 | v5 | Particle balance as a diagnostic: steady anisotropic diffusion of n on the converged field, with an RMF edge source and n = 0 at the walls. Then power balance (0.6 kW) to set n and T. |
| 4 | later | Fully coupled continuity, momentum with neutral drag, Ohm's law with RMF torque, and GS. Add the time-averaged RMF pressure B_ω²/2μ₀. Rod and end-wall limiter. |

**To do**
- [ ] v3: replace uniform `B_w` with B_ω(r, z) from the penetration code. Test the fixed-n_O normalisation, which risks the fold near the FRC limit.
- [ ] v3: scan B₀ at fixed B_ω (17–25 G) and compare Rs and Ip with the trend in Jones's Fig. 5.
- [ ] Validation: rerun at h = 0.25 cm (Rs and Ip should change by less than 1%). Run the Solov'ev benchmark Iθ/B_ext = 5R/μ₀ against Jones's 92 A/G.
- [ ] Fit Φ_trap (or n_O) and B_ω to the hs_y change of about +45 G and the flux-loop step.
- [ ] v4: ion rotation.
- [ ] Low priority, measurements: Hall sensor z position, absolute B_ω from the b-dots, coil current during shots, a new DC Bz(z) scan to refine the coil geometry.

---

## Appendix: Green's function of Δ* from Ampère's law

**1. Ampère's law in terms of A.** With B = ∇ × A, the Coulomb gauge ∇·A = 0, and no displacement current, ∇ × B = μ₀J becomes ∇²A = −μ₀J. The point-source solution of ∇²g = −δ³(x − x′) is g = 1/(4π|x − x′|) (Gauss's theorem on a small sphere), so

  A(x) = (μ₀/4π) ∫ J(x′) / |x − x′| d³x′

**2. One circular wire.** Put a current I in a loop of radius a at height b, so J = I δ(r′ − a) δ(z′ − b) φ̂′. Only A_φ is nonzero. At the field point (r, φ = 0, z) the source direction projects as φ̂′·φ̂ = cos φ′, which gives

  A_φ = (μ₀ I a / 4π) ∫₀^{2π} cos φ′ dφ′ / √[r² + a² − 2ar cos φ′ + (z − b)²]

**3. Reduce to elliptic integrals.** Substitute φ′ = π − 2β, so cos φ′ = 2 sin²β − 1. The denominator becomes D²(1 − k² sin²β), with D² = (r + a)² + (z − b)² and k² = 4ar/D². The integrand is even in β, so

  A_φ = (μ₀ I k / 2π) √(a/r) ∫₀^{π/2} (2 sin²β − 1) / √(1 − k² sin²β) dβ

Using 2 sin²β − 1 = (2/k² − 1) − (2/k²)(1 − k² sin²β), with K = ∫dβ/Δ and E = ∫Δ dβ:

  A_φ = (μ₀ I / πk) √(a/r) [(1 − k²/2) K(k) − E(k)]

**4. Flux per ampère.** ψ = r A_φ, which gives

  **G(r, z; a, b) = (μ₀ / πk) √(ar) [(1 − k²/2) K(k) − E(k)]**

SciPy's `ellipk(m)` and `ellipe(m)` take m = k².

**5. G is the Green's function of Δ*.** With ψ = rA:

  Δ*ψ = r (∂r²A + r⁻¹ ∂rA + ∂z²A − A/r²) = r (∇²A)_φ = −μ₀ r J_φ

So Δ*G = −μ₀ r δ(r − a) δ(z − b), and by superposition

  ψ = ψ_ext + Σ G (Jθ ΔA′)

Each grid cell is a filament carrying I = Jθ Δr Δz. The area element is the poloidal area, not 2πr dr dz. On the half domain, each cell gets a mirror cell at −z′.

**6. Checks.**
- **Far field (k → 0):** (1 − k²/2)K − E ≈ πk⁴/32, so ψ ≈ μ₀ m r² / [4π (r² + z²)^{3/2}] with m = Iπa². This is a dipole.
- **Near the wire (k → 1):** ψ ≈ (μ₀ I a / 2π)[ln(8a/ρ) − 2], the thin-loop inductance.
- **On the axis:** ψ = 0.

**How it is used.** Δ*ψ = −μ₀ r J is linear, so the solver puts ψ on the box edge from the Green's sum (a fixed matrix M, built once). It then solves the interior by finite differences. The box acts like an infinite domain, which is right for a glass vessel. The nonlinearity of the plasma problem is handled by the Picard loop, with J held fixed during each linear solve.

## References

Not all checked:
- I. R. Jones, *Phys. Plasmas* **6**, 1950 (1999): rotamak review, Figs. 3, 5 and 6.
- Yu. Petrov *et al.*, *Phys. Plasmas* (2010): RMF-FRC with the Solov'ev model. **Volume and page unverified.**
- L. C. Steinhauer, *Phys. Plasmas* **6**, 2734 (1999): ωe is a flux function. **From memory, unverified.**
- R. D. Milroy, *Phys. Plasmas* (1999–2000): RMF penetration, the γ and λ parameters. **From memory, unverified.**
- Swanson and Cohen: exponential rigid-rotor equilibrium. **From memory, unverified.**
