# Measurements: Q-REX data behind the solver inputs

These are the lab data and analyses that justify the inputs of `v1` and `v2`: the bias coil geometry, the bias field and the Hall sensor position. The reference for the coils and the Hall probe is the paper repository jtpaquet/Hall-probe-paper (Sec. 5, `data/bias_field_scan/fit_bias_field.py`). To reproduce every number below, run `python measurements/bias_coils/bias_field_analysis.py` from the repository root.

## Files

| File | Content |
|---|---|
| `bias_coils/bias_field_points.csv` | DC on-axis field scan, copied from Hall-probe-paper: 230 shots, 46 positions every 2 cm, 1–5 batteries. Field from the three Hall channels through the full calibration matrix. Columns: `batteries`, `z_cm` (from the nominal midplane, probe z = 60 cm), `I_A` (0.25 Ω shunt), `Bx_G`, `By_G`, `Bz_G`, `B_axial_G` (the norm, used in the fit). **Used by the analysis.** |
| `bias_coils/Battery_summary.csv` | The same scan (shots 4949–5178) with the field from the y channel alone, about 3.5% low. Superseded, kept for reference. Columns: `folder` (series), `shot`, `z` (cm, probe scale), `I_avg_A`, `I_std_A`, `B_G`, `B_std_G`, `B_per_I_G_per_A`, `B_per_I_std_G_per_A`. |
| `bias_coils/Q-REX_bias_coils_uniform_J.pdf` | Ruler and circumference measurements, and the recipe for modelling the coils in the solver. Its fit (N = 163, 2.04 G/A) uses `Battery_summary.csv` and is superseded by the values below. |
| `bias_coils/bias_field_analysis.py` | Refits the scan, gives the bias field during the shots and infers the Hall sensor position. |
| `shots/4930_249.3kHz_43dc_49mTorr_ds2000.csv` | Shot 4930 (reversed bias), downsampled. Columns: `t_s` (s), `I_rog_1_env`, `I_rog_2_env` (RMF currents, A), `bdot_x/y/z_env` (RMF field envelopes, G), `v_loop`, `V_loop_int` (flux loop), `hs_y` (axial Hall sensor, G). |
| `shots/4931_249.3kHz_43dc_50mTorr_ds2000.csv` | Shot 4931 (normal bias), same columns. |
| `shots/shots_4930_4931_summary.pdf` | Summary plots of both shots. Bias on at about 25 ms, RMF on from about 90 to 490 ms, with RMF current ellipses and b-dot ellipses. |

Common shot conditions: RMF at 249.3 kHz (measured f₀ ≈ 248.1 kHz), 43% duty cycle, argon at 49–50 mTorr. RMF current amplitude is 9.0 A in shot 4931 and 11.0 A in shot 4930. The b-dot RMF amplitude √(ab) is 1.64 G and 0.92 G respectively; the b-dots are uncalibrated in absolute terms.

## Bias coil circuit

- **Shots 4930/4931:** 5 batteries → coils (two in series) → 2 Ω series resistor, added to lower the current → 0.2 Ω power resistor, which limits the current in case of a short.
- **DC scan (4949–5178):** the same circuit plus a 0.25 Ω shunt to read the current.
- The 20 G used earlier came from battery scaling before the 2 Ω resistor was added. It is superseded.

## Derived values

| Quantity | Value | How |
|---|---|---|
| Coil faces | z = ±24.22 and ±26.20 cm from the coil-pair midplane | Ruler, coil to coil, inner and outer faces (48.43 and 52.40 cm). |
| Coil outer radius | 17.35 cm | Bottom-coil circumference, 109.0 cm. |
| Coil radial width, inner radius | 1.75 cm, 15.60 cm (mean radius 16.5 cm) | Uniform-J fit: 1.75 ± 0.19 cm (bootstrap, paper) with all series, 1.73 cm with 1–4 batteries. |
| Effective turns N | 169 per coil (168.8) | Fit: ± 0.5 (fit) ± 7 (shunt, 4%); 167.6 with 1–4 batteries. The winding has 150 turns: the inductance (30.3 mH measured, 29.0 mH computed for 150 turns, 37 mH for 169) says the shunt reads low. The field depends only on N·I, so with I on the shunt scale this cancels. |
| Coil-pair midplane | z0 = −0.43 ± 0.06 cm from the nominal midplane (probe z = 59.57 cm) | Fit. |
| B/I at the centre | 2.11 G/A | Model, rms residual 0.11 G/A over the scan (about 3 mm of probe position where the profile is steepest). Mirror ratio 3.1. |
| Coil current, DC scan (5 batteries, with shunt) | 8.05 A | Shunt. The 5-battery field at the centre is 17.33 G, 2% above the fit times this current. |
| Bias field at the centre, shots 4930/4931 (no shunt) | **17.9 ± 0.5 G** | R = 5 V_bat / I = 7.89 Ω for V_bat = 12.7 V (assumed). Removing 0.25 Ω multiplies the 5-battery field by R/(R − 0.25) = 1.033. |
| Solver input | I_coil = 8.48 A, N = 169 | Shunt-scale current that gives 17.9 G with N = 169 (only N·I matters). |
| Hall sensor vacuum reading, shots | 25.5 G (4930) and 25.6 G (4931) from the three channels; hs_y alone 24.3 and 24.4 G | Mean at 40–80 ms (bias on, RMF off), minus the zero offset before 15 ms. The board is pitched 8.7° in the tube. |
| Hall sensor position | **on the axis, 9.8 ± 0.3 cm from the coil-pair midplane** | B/I = 25.6 G / 8.48 A = 3.02 G/A on the fit gives 9.9 cm; the measured 5-battery curve gives 9.7 cm below and 9.9 cm above. The side cannot be told apart by symmetry. |
| hs_y change with plasma | +41.1 G (4931), +44.3 G (4930) | Mean at 200–380 ms minus the vacuum value. Shot 4931 goes from −24.4 to +16.6 G. About 27 G of the change appears in the first 14 ms, before the plasma couples, and hs_z sits at the −10 V DAQ limit with the RMF on, so part of it may be the probe's response to the RMF. Treat it as an upper bound until shots with the RMF and no gas. |

## Caveats

- **Hall sensor calibration.** It does not cancel: it enters both the coil fit and the sensor reading (0.4%).
- **Coil current during the shots.** It was not measured. It is inferred from the scan, and the battery voltage (12.7 V) is assumed.
- **Shunt.** It reads the current low by more than its 4% tolerance (N = 169 against 150 turns). Checking it against a known current would settle this; the field does not depend on it.

## Hall probe (`hall_probe/`)

The three-axis Hall probe that measured the bias field: its calibration, its circuits and the figures of the article draft. Only processed data are kept here. The raw calibration runs (`hs_calib_data_{x,y,z}/*.csv`, `field_{X,Y,Z}/*.h5`) and the raw scan shots 4949–5178 are not in the repository.

| File | Content |
|---|---|
| `calibration_dc/Summary_calib_{x,y,z}.csv` | DC calibration, 2026-12-02: one row per run (30 per Helmholtz pair, ±1–15 V supply), with the coil current step, the field step (µT) and the step of each channel (mV), from the coil-on minus coil-off averages. |
| `calibration_dc/Calibration_factors.csv`, `Calibration_matrix.csv`, `Calibration_matrix_inverse.csv` | DC sensitivity matrix S (mV/µT, V = S B) from linear fits, and its inverse. Coil constants 1.110, 1.383 and 0.963 G/A (±0.005). |
| `calibration_dc/DC_sensitivity_mV_per_G.csv` | The same fits in mV/G, as in the article table. |
| `calibration_ac/Summary_calib_AC_{X,Y,Z}.csv` | AC calibration: one row per frequency (50 points, 1–300 kHz target), with sine-fit amplitude, gain and phase of each channel. |
| `calibration_ac/Calibration_factors_AC.csv`, `Calibration_matrix_AC.csv`, `Calibration_matrix_inverse_AC.csv` | Complex sensitivity S(f) in mV/G and its inverse, per frequency. |
| `calibration_dc/Sensor_tilt.csv` | Tilt of each sensor from its nominal axis, from the rows of S: θ = arccos(S_ii/\|S_i\|), errors by Monte Carlo over the S uncertainties, and the unit sensitivity direction. |
| `kicad/` | KiCad 7 schematics: one amplifier channel (`amplifier_channel.kicad_sch`, simplified from the board) and the Helmholtz sine driver for the AC calibration (`hh_driver.kicad_sch`, from `HH_driver_5_turns_square.asc`). Netlists checked against the board and the LTspice file. |
| `figures/` | Sensor board renders, the amplifier channel and HH driver schematics (exported from `kicad/`), shot 4931 with its averaging windows (`hall_shot_4931`) and the data figures (PDF and PNG). `bias_field_vs_z` is an early version fitted to `Battery_summary.csv` (y channel only, N = 163); the current one is `Figures/bias_field_vs_z.pdf` in Hall-probe-paper. |
| `scripts/` | `render_board.py` + `sexp.py` (3D render of the KiCad sensor board); `kisch.py` (minimal KiCad schematic writer), `amp_sch.py` and `driver_sch.py` (write the two schematics), `ki_export.sh` (cropped PDF, PNG and netlist with kicad-cli); `make_figures.py` (calibration and field figures); `grab.py` + `eq_figs.py` (shot and equilibrium figures, see below). |

Results:

- **DC sensitivity:** x 71.2 ± 0.4, y 68.1 ± 0.3 and z 68.0 ± 0.4 mV/G, R² > 0.9998. Condition number of S: 1.33.
- **Sensors:** AKM EQ-730L for x and y (upright SIP), EQ-430L for z (flat). Cable: SFTP Cat 7, shield grounded at the amplifier end.
- **Cross-axis pickup and tilt:** the y channel picks up 26% of the Z field and the x channel 7.6%; the rest is below 2%. As tilts: x 4.35 ± 0.14°, y 14.80 ± 0.15°, z 0.52 ± 0.08°. The flat z sensor shows the board sits square in the jig, so the two upright sensors lean toward the board normal. On the Q-REX axis, the field is purely axial, so this does not affect the bias scan.
- **AC response:** flat at 70–72 mV/G up to a few kHz, −3 dB at 10.6–11.3 kHz (simulated ladder 11.2 kHz), −90° at 11.8–12.8 kHz, and a floor of 1–2 mV/G near 250 kHz (pickup).
- **AC channel names:** the AC files call the channels `bdot_x/y/z`. On axis, coil X maps to `bdot_x`, coil Y to `bdot_z` and coil Z to `bdot_y`, so `bdot_y` and `bdot_z` are swapped relative to the DC `HS_y` and `HS_z`.

To rebuild the figures: `python hall_probe/scripts/make_figures.py "<2026-12-02 - HS calib folder>" measurements <out_dir>`. The raw-run figure (`dc_calib_raw`) needs the raw run `hs_calib_data_x/15v.csv` from the calibration folder.

Schematics: `python hall_probe/scripts/amp_sch.py <dir>` (or `driver_sch.py`), then `hall_probe/scripts/ki_export.sh <dir>/<name>.kicad_sch <out>`. Needs KiCad 7 and its symbol library in `/usr/share/kicad/symbols`.

Shot and equilibrium figures (`hall_probe/figures/hall_shot_4931`, `equilibrium_figures/eq_*`): from a scratch folder, `python <repo>/measurements/hall_probe/scripts/grab.py <repo>` (runs v1 and v2, writes `eq.pkl`), then `python <repo>/measurements/hall_probe/scripts/eq_figs.py eq.pkl <repo>/measurements <out_dir>`.

**Shot 4931 windows:** offset 0–15 ms, vacuum bias 40–80 ms (50 samples at 0.8 ms), before the RMF turns on at 90 ms; plasma 200–380 ms.

## Equilibrium figures (`equilibrium_figures/`)

Flux maps and midplane profiles of the vacuum field and the v1 (rigid rotor, Solov'ev) and v2 (torque balance) equilibria, and the axial Hall field in shots 4930/4931, as used in the equilibrium paper draft.
