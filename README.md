# Q-REX free-boundary Grad–Shafranov equilibrium (PHYS 994)

**Summary.** Three small Python solvers for the axisymmetric equilibrium of the RMF-driven FRC in Q-REX. They add what the RMF penetration model lacks: the bias field and the real coil and vessel geometry. Each script runs in about 2 s on a laptop and draws one figure.

| File | What it does |
|---|---|
| `v0_gs_free_boundary_min.py` | Barebones. Uniform bias field and a rigid rotor (ωe = ω_RMF). One map and the midplane profiles. |
| `v1_gs_free_boundary_min.py` | Real bias coils. Rigid rotor and Solov'ev side by side, with 1-D cuts and the force-balance residual. |
| `v2_gs_free_boundary_omega_const.py` | Constant ωe set by the RMF torque balance (B_ω is an input). Run from two starting states (uniform n, and v1) to check that the solution is unique. |

Run with `python vN_....py`. Needs numpy, scipy and matplotlib.

`measurements/` holds the lab data and analyses behind the inputs (bias coil geometry, bias field, Hall sensor position, shots 4930/4931). See `measurements/README.md`.

---

## 1. Project

**Problem.** The RMF penetration model gives the RMF fields and the driven current, but it does not include the DC bias field, so it cannot predict the field reversal or how the FRC depends on the bias. This project solves for the poloidal equilibrium of the plasma in the measured coil field, inside the glass vessel and with no flux conserver.

**Goals**
1. Find the equilibrium flux ψ(r, z), the separatrix and the profiles of n, Bz and Jθ for Q-REX conditions.
2. Close the model with physics (torque balance, then particle and power balance) rather than free profile parameters.
3. Compare with the measurements: the hs_y field change (+41 G in shot 4931, +44 G in reversed-bias shot 4930, on the axis 9.8 cm from the midplane), flux loops and photos of the discharge.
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
- **Coils (v1, v2):** each coil is a uniform-J rectangle carrying N·I. They are not put on the grid: the bundle is only 3–4 cells, and gridding it gives about 4.5% error at the vessel corner, 4.5 mm from the coil. Instead ψ_ext is computed once on every node as a Green's-function sum over 8 × 8 Gauss–Legendre filaments per coil. This is converged to 10⁻⁷ in |B| in the vessel and matches the closed-form on-axis field. Since Δ*ψ_ext = 0 in the vessel, Ampère's law in the residual uses the plasma part ψ − ψ_ext.
- **Iteration:** Picard iteration under-relaxed by 0.3. At each step the amplitude is fixed by the O-point flux ψ_O, equivalently the trapped flux Φ_trap = 2π|ψ_O|. Fixing Ip instead fails, because Ip(plasma strength) has a fold.
- **Convergence check:** the force-balance residual |J × B − ∇p| / |∇p|, with J taken from Ampère's law. It reaches about 10⁻⁸.

**Geometry** (from jtpaquet/FRCvisualization and the DC characterisation)
- **Vessel:** 315.0 mm diameter by 475.4 mm tall. Plasma is allowed only inside it.
- **Bias coils** (`measurements/bias_coils/`): uniform-J rectangles at r = 15.60–17.35 cm and z = ±(24.22–26.20) cm, with N = 163 effective turns each.
  - The axial faces come from a ruler and the outer radius from the circumference (109.0 cm).
  - The radial width (1.75 cm), N and the midplane were fitted to the on-axis DC scan (shots 4949–5178, 1–5 batteries, 230 points). The result is B/I = 2.04 G/A at the centre and 0.09–0.12 G/A rms.
  - The coil-pair midplane is at z = 59.56 cm on the probe scale.
  - The field depends only on N·I. With N = 163 and the current on the same shunt scale, the shunt calibration error cancels.
- **Coil current:** the circuit during the shots was 5 batteries, the coils, a 2 Ω series resistor and a 0.2 Ω protection resistor. The DC scan added a 0.25 Ω shunt and read 8.05 A. Without the shunt the current is 3.2% higher, I = 8.31 ± 0.15 A, which gives **B₀ = 16.9 G** at the centre. The earlier 20 G estimate predates the 2 Ω resistor.
- **Hall sensor (hs_y):** on the axis, **9.8 ± 0.3 cm** from the midplane. It reads 24.4 G in vacuum, which is B/I = 2.93 G/A on the measured curve. That puts it at probe z ≈ 49.7 or 69.5 cm; the side is not determined by the data.

**Inputs and placeholders**

| Input | Value | Status |
|---|---|---|
| I_coil | 8.31 A × 163 turns → B₀ = 16.9 G | measured (DC scan, corrected for the 0.25 Ω shunt). v0 still uses a uniform 20 G |
| T = Te + Ti | 5 eV | placeholder. Sustaining argon ionisation needs Te ≈ 2–4 eV |
| f_RMF | 249.3 kHz | measured |
| B_ω | 5 G | placeholder (needs absolute b-dot calibration) |
| Fill pressure | 50 mTorr Ar (n_n = 1.6 × 10²¹ m⁻³) | measured |
| σ_en | 10⁻¹⁹ m² | estimate for a few eV |
| Φ_trap | 22 µWb | free parameter (v1 and v2). Should become an output |

## 3. Current results (B₀ = 16.9 G from the coils, T = 5 eV; v0: uniform 20 G)

| | v0 (uniform bias) | v1 rigid rotor | v1 Solov'ev | v2 (B_ω = 5 G) |
|---|---|---|---|---|
| ωe/ω_RMF | 1 | 1 | – | 0.047 |
| Ip | −974 A | −609 A | −550 A | −1068 A |
| Rs | 10.5 cm | 12.3 cm | 11.2 cm | 15.6 cm (at the wall) |
| Bz(0, 0) | −20.3 G | −13.7 G | −22.3 G | −11.1 G |
| n_max | 4.6 × 10¹⁸ m⁻³ | 3.5 × 10¹⁸ m⁻³ | 3.9 × 10¹⁸ m⁻³ | 1.8 × 10¹⁹ m⁻³ |

**Findings**
- **Shape and size:** the coils, not the pressure profile, mostly set the separatrix shape. For a separatrix at the wall, as in Jones's Fig. 5, the trapped flux must be about 10 µWb per radian.
- **Rotation:** at 50 mTorr, electron–neutral friction dominates, at 86% of the friction in v2. With γ ≈ 0.3 the electrons rotate at only about 5% of ω_RMF, the density is nearly flat, and the FRC fills the vessel.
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
- [ ] v3: scan B₀ at fixed B_ω (about 12–25 G) and compare Rs and Ip with the trend in Jones's Fig. 5.
- [ ] Validation: rerun at h = 0.25 cm (Rs and Ip should change by less than 1%). Run the Solov'ev benchmark Iθ/B_ext = 5R/μ₀ against Jones's 92 A/G.
- [ ] Fit Φ_trap (or n_O) and B_ω to the hs_y change (+41 G in shot 4931, sensor on the axis 9.8 cm from the midplane) and the flux-loop step.
- [ ] v4: ion rotation.
- [x] New DC Bz(z) scan, coil geometry refit, coil current during the shots and Hall sensor z position (`measurements/bias_coils/`).
- [ ] Low priority, measurements: absolute B_ω from the b-dots, which side of the midplane the Hall sensor is on, a coil-current monitor during shots.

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
