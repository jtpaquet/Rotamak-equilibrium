# v3 trial: particle balance, ω_e(ψ), a closed model, and the RMF in time

An exploration of v3 in cumulative "ideas"; each one builds on the previous one. All ideas share `v3_core.py`
(the solver, options in `IDEAS[k]`) and `v3_plots.py`. Every idea has its own script and PDF, with the vacuum state,
the final state, a comparison with v2 and the idea's own plots. `v3_summary.pdf` has one page per idea. `v3_overview.pdf` is the short version: v0, v1, v2, then one page per idea with the idea, the method and the result in one line each above its main plots.

```
python v3/v3_summary.py                   # one page per idea (about 2 min; idea 8's page needs v3_idea8_scan.json)
python v3/v3_overview.py                  # v0, v1, v2 + one line per idea (about 2 min; needs the idea 8 and 9 JSON files)
python v3/v3_idea1_particle_balance.py    # each idea: its own PDF (idea 5 runs scans, about 10 min)
python v3/v3_idea7_rmf_formation.py       # PDF + two videos (about 15 min, needs ffmpeg)
python v3/v3_idea8_self_consistent.py     # PDF + v3_idea8_scan.json (about 30 min)
python v3/v3_idea9_formation.py           # PDF + two videos + v3_idea9_traces.json (about 30 min; --replot redraws)
```

Requirements: numpy, scipy, matplotlib; numba for ideas 7–8 (`v3_rmf_time.py`); ffmpeg for the videos.

## Ideas

| # | Script | What changed | Result at 50 mTorr, 17.9 G |
|---|---|---|---|
| 1 | `v3_idea1_particle_balance` | Continuity with a source from RMF ionisation and a sink at the wall. Ions are dragged by the neutrals, so Γ = −D(∇n + n∇U), D = μ_i(Te + Ti), U = (1/T)∫ω_e dψ. Te from ionisation = losses. Peak density and B_ω = 5 G from v2. | Te 1.6 eV, Ip −506 A, no reversal. The RMF would absorb 47 kW for 5.7 kW of ionisation losses: inconsistent. No solution with v2's trapped flux. |
| 2 | `v3_idea2_source_sink` | Argon cross-sections (Lieberman), Bohm wall, and B_ω set so that the RMF pays for the ionisation. | B_ω drops to 1.5 G (antenna ≈ 1.5 G). Ip −110 A, no reversal. |
| 3 | `v3_idea3_omega_flux_surface` | ω_e(ψ) from the torque balance on each flux surface, ω⟨a⟩/⟨a + b⟩. | e–i friction slows the dense core: ω_e/ω from 0.004 (core) to 0.05 (edge). The current moves outward. Ip −94 A. |
| 4 | `v3_idea4_omega_penetration` | RMF field from the linear skin effect at the slip frequency, not a uniform B_ω r. | The RMF is screened from the core (skin depth ≈ 2.4 cm). B_ω (vacuum) must be 6.3 G for the same power. Ip −86 A. |
| 5 | `v3_idea5_closed_model` | The absorbed power (600 W) sets the density. Inputs are only the coil current, pressure, RMF frequency and power. | n_max 1.6e18 m⁻³, Te 1.6 eV, B_ω needed 1.55 G (antenna 1.47 G, b-dot 1.64 G). Ip −14 A, field change at the Hall sensor −0.4 G. |
| 6 | `v3_idea6_closed_energy` | **6C**: the n = 1 RMF current closes inside the vessel (∇·J = 0, J·n = 0 at the walls, magnetised-electron tensor along the bias field, solved with A_z; checked against the analytic finite cylinder in `v3_idea6C_closure_check`). **6A**: Te(ψ) from the electron energy balance on each flux surface (`v3_idea6A_energy_check`). | B_ω needed 2.29 G (6C alone 2.05 G): the closed current carries less J_z, so idea 5's agreement with the antenna was partly luck (now 40 % above the b-dot). Te(ψ) 1.4–1.8 eV. Ip −13 A: unchanged. |
| 7 | `v3_idea7_rmf_formation` | NumericalRMF (Milroy 1999: Hall term, fixed ions) ported to physical units with idea 5's n(r) and η(r) (`v3_rmf_time.py`, numba; matches `rmf_solver.py` to 2e-4). The driven current is put in the real geometry with the coils at each time step. Videos `v3_idea7_qrex.mp4`, `v3_idea7_frc.mp4`. | Shot 4931 (1.47 G): γ = 0.25 against γ_c = 3.6; Ip −8 A in about one RMF period, no FRC. 30 G: the field reverses within about half a period (Ip −627 A, Bz(0,0) −3.2 G), but would absorb 23 kW. Density frozen at the 600 W value: only 50 mTorr reverses (from 20 G). |
| 8 | `v3_idea8_self_consistent` | Idea 7, but the density follows the power the RMF deposits (idea 5 solved with P_in = P_abs of the RMF column). | Shot 4931: the RMF deposits 335 W (n_max 9.2e17, Ip −9 A). Reversal: 5 mTorr from 24 G (147 A of antenna current, 38 kW), 10 mTorr from 32 G (78 kW); none up to 50 G at 20 and 50 mTorr. With the density frozen (idea 7) 50 mTorr reversed first; with the density following the power it is the worst: the collisions grow with n. Low pressure wins (hotter, less collisional). Reversal needs ≥ 60× the 600 W supply. |
| 9 | `v3_idea9_formation` | The formation in time on the plasma time scale: the density grows from a seed as the RMF ionises the gas, dP/dt = (P_abs − P)/τ_p with P = e E_T N/τ_p, on a table of idea-8 states. Videos `v3_idea9_qrex.mp4`, `v3_idea9_frc.mp4`. | Shot 4931: the density rises with τ_p ≈ 1.1 ms and settles in ≈ 9 ms at 9e17 m⁻³, Ip −8 A. 30 G at 5 mTorr: P_abs grows faster than P, the density runs away in ≈ 0.3 ms, the field reverses at 0.23 ms and the current **overshoots** to −3.8 kA (Bz(0,0) −105 G) while the plasma is dense enough to carry it and still collisionless enough to follow the RMF; then the collisions catch up and it settles at idea 8's state (−0.7 kA, −3.6 G) within 1 ms. |

Not kept: **6B**, stepwise ionisation through the argon metastables (branch `idea6B-metastable`): 4–19 % of the
ionisation, Te almost unchanged.

## Findings

- **Which model**: idea 6 for the Q-REX steady state (idea 5 + the two corrections that survived the checks); ideas 7–9
  for what it would take and how it forms in time. All of them agree: with shot 4931's RMF the plasma current is ≈ 10–15 A,
  far from an FRC.
- At 50 mTorr the electrons are collisional (γ = ω_ce(B_ω)/ν_e ≈ 0.3) and the RMF only partly penetrates (λ = R/δ ≈ 3–4).
  Milroy's threshold γ_c ≈ 1.1 λ is 10–15 times away. The current is set by the momentum balance (RMF torque = e–n and
  e–i friction), not by the penetration details: every change of the RMF model moved B_ω but left Ip within 10 %.
- The power balance reproduces the measured RMF amplitude within a factor ≈ 1.5 with no fitted parameter (idea 5: 1.55 G,
  idea 6: 2.29 G; measured 1.47–1.64 G).
- The neutrals hold most of the plasma pressure (80 % of ∇p goes into ion–neutral drag): not a magnetically confined
  equilibrium at 50 mTorr.
- An FRC needs γ above γ_c and enough electrons to carry the current. Raising B_ω raises the absorbed power and with it the
  density and the collisions (idea 8): reversal needs ≥ 38 kW (≥ 60× the 600 W supply), and is easier at low pressure
  (5–10 mTorr). Formed from a seed (idea 9), the current overshoots by ×5 before the collisions catch up.

### Checks run on the model (swarm review)

- Numerics: grid h → h/2 changes < 0.6 %; skin effect within 1 % of the analytic Bessel solution; Bohm flux 3e-4;
  particle conservation 2e-9; power identities 2e-4; GS residual 3e-6; Hall-sensor field against Biot–Savart 3e-3.
  Fixed: flux-surface bins with tent weights (the Picard iteration could lock into a 2-cycle), faster RMF solve, grid check.
  Known: the wall half-cell is first order (0.5–0.9 % in the U test).
- Measurements: the 41 G change of `hs_y` in shot 4931 is almost all pickup (the reversed-bias shot 4930 shows the same);
  the plasma field at the sensor is < 1.5 G. The flux loop bounds |Ip| ≲ 50–120 A: the model's −14 A is consistent but
  below the floor. The b-dot/antenna screening ratio 0.57 matches the model's 0.60. The shots without gas at matched
  antenna current, a bias-current monitor and the flux-loop geometry would discriminate best.
- Antenna current: 9.03 A (4931) and 11.19 A (4930); the 43 % "duty cycle" is the switching, and 600 W is the supply limit.

## Limits

Ions at the gas temperature, no time-averaged RMF pressure, steady state over the pulse, 2D axisymmetric average of the
n = 1 RMF. Idea 6: the field of the closing currents (J_r, J_θ) is left out, and 5 mTorr is not robust (qualitative).
Ideas 7–9: 1D infinite column for the RMF (Milroy's n = 1 A_z, n = 0 B_z truncation), ions at rest, uniform Te, the
density shape and confinement time from idea 5 (they ignore the closed flux surfaces of a reversed state), no neutral
depletion (16 % ionised at the peak of the 5 mTorr, 30 G case).
