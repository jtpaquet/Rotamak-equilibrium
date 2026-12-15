# v3 trial: particle balance, ω_e(ψ) and a closed model

An exploration of v3 in cumulative "ideas"; each one builds on the previous one. All ideas share `v3_core.py`
(the solver, options in `IDEAS[k]`) and `v3_plots.py`. Every idea has its own script and PDF, with the vacuum state,
the final state, a comparison with v2 and the idea's own plots. `v3_summary.pdf` has one page per idea.

```
python v3/v3_summary.py                 # one page per idea (about 30 s)
python v3/v3_idea1_particle_balance.py  # each idea: its own PDF (idea 5 runs scans, about 10 min)
```

## Ideas

| # | Idea | What changed | Result at 50 mTorr, 17.9 G |
|---|---|---|---|
| 1 | `v3_idea1_particle_balance` | Continuity with a source from RMF ionisation and a sink at the wall. Ions are dragged by the neutrals, so Γ = −D(∇n + n∇U), D = μ_i(Te + Ti), U = (1/T)∫ω_e dψ. Te from ionisation = losses. Peak density and B_ω = 5 G from v2. | Te 1.6 eV, Ip −506 A, no reversal. The RMF would absorb 47 kW for 5.7 kW of ionisation losses: inconsistent. No solution with v2's trapped flux. |
| 2 | `v3_idea2_source_sink` | Argon cross-sections (Lieberman), Bohm wall, and B_ω set so that the RMF pays for the ionisation. | B_ω drops to 1.5 G (antenna ≈ 1.5 G). Ip −110 A, no reversal. |
| 3 | `v3_idea3_omega_flux_surface` | ω_e(ψ) from the torque balance on each flux surface, ω⟨a⟩/⟨a + b⟩. | e–i friction slows the dense core: ω_e/ω from 0.004 (core) to 0.05 (edge). The current moves outward. Ip −94 A. |
| 4 | `v3_idea4_omega_penetration` | RMF field from the linear skin effect at the slip frequency, not a uniform B_ω r. | The RMF is screened from the core (skin depth ≈ 2.4 cm). B_ω (vacuum) must be 6.3 G for the same power. Ip −87 A. |
| 5 | `v3_idea5_closed_model` | The absorbed power (600 W) sets the density. Inputs are only the coil current, pressure, RMF frequency and power. | n_max 1.6e18 m⁻³, Te 1.6 eV, B_ω needed 1.55 G (antenna 1.47 G, b-dot 1.64 G): an independent check that passes. Ip −14 A, field change at the Hall sensor −0.4 G (measured: 41 G). |

## Findings

- At 50 mTorr the electrons are collisional (γ = ω_ce(B_ω)/ν_e ≈ 0.3) and the RMF hardly penetrates (λ = R/δ ≈ 4). In Milroy's terms
  γ ≪ λ, so the RMF cannot drive a large current. With 600 W the plasma current is about 14 A, far from an FRC.
- The model's power balance reproduces the measured RMF amplitude with no fitted parameter.
- Most of the 41 G change of hs_y cannot be plasma current in this model; the RMF shots without gas should test the pickup.
- The neutrals hold most of the plasma pressure (80–90 % of ∇p goes into ion–neutral drag); this is not a magnetically confined
  equilibrium at 50 mTorr.

## Limits

Uniform Te, single-step ionisation, linear RMF (Q-REX is far below the nonlinear threshold), ions at the gas temperature,
no time-averaged RMF pressure, steady state over the 43 % duty cycle, 2D axisymmetric average of the n = 1 RMF.
