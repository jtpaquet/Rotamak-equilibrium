# Measurements: Q-REX data behind the solver inputs

These are the lab data and analyses that justify the inputs of `v1` and `v2`: the bias coil geometry, the bias field and the Hall sensor position. To reproduce every number below, run `python measurements/bias_coils/bias_field_analysis.py` from the repository root.

## Files

| File | Content |
|---|---|
| `bias_coils/Battery_summary.csv` | DC on-axis field scan: shots 4949–5178, Hall sensor B_y every 2 cm from z = 10 to 100 cm (probe scale), with 1–5 batteries. Coil current on a 0.25 Ω shunt. Columns: `folder` (series), `shot`, `z` (cm), `I_avg_A`, `I_std_A`, `B_G`, `B_std_G`, `B_per_I_G_per_A`, `B_per_I_std_G_per_A`. |
| `bias_coils/Q-REX_bias_coils_uniform_J.pdf` | Ruler and circumference measurements, the uniform-J fit to the scan, and the recipe for modelling the coils in the solver. |
| `bias_coils/bias_field_analysis.py` | Refits the scan, gives the shot coil current and infers the Hall sensor position. |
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
| Coil radial width, inner radius | 1.75 cm, 15.60 cm | Uniform-J fit: 1.76 ± 0.09 cm with all series, 1.74 cm without the 5-battery series. |
| Effective turns N | 163 per coil | Fit: 164.7 with all series, 162.3 without the 5-battery series. The shunt adds ±4% systematic. The field depends only on N·I, so with I on the shunt scale this cancels. |
| Coil-pair midplane on the probe scale | z = 59.56 ± 0.03 cm | Fit. The minimum of B/I in each series gives 59.4–59.7 cm. |
| B/I at the centre | 2.04 G/A | Model with N = 163. The measured minimum is 2.00–2.08 G/A. |
| Coil current, DC scan (5 batteries, with shunt) | 8.05 A, sagging from 8.26 to 7.98 A over the scan | Shunt. The model gives 16.4 G at the centre; the probe read 16.7 G at z = 60 cm. |
| Coil current, shots 4930/4931 (no shunt) | **8.31 ± 0.15 A** | Total resistance R = 5 V_bat / I = 7.8–8.1 Ω for V_bat = 12.6–13.0 V. Removing 0.25 Ω multiplies I by R/(R − 0.25) = 1.032. The error covers the battery EMF and the sag. |
| Bias field at the centre, shots | **16.9 G** | 2.04 G/A × 8.31 A. This is the `I_coil` input in v1 and v2. |
| Hall sensor vacuum reading, shots | 24.3 G (4930) and 24.4 G (4931) | Mean of hs_y at 40–80 ms (bias on, RMF off), minus the zero offset before 15 ms. |
| Hall sensor position | **on the axis, 9.8 ± 0.3 cm from the midplane** (probe z ≈ 49.7 or 69.5 cm) | B/I = 24.4 G / 8.31 A = 2.93 G/A on the measured curve. The model and the data agree to 0.1 cm. Inside the vessel this is the only solution, but the side cannot be told apart by symmetry. |
| hs_y change with plasma | +41.1 G (4931), +44.3 G (4930) | Mean at 200–380 ms minus the vacuum value. Shot 4931 goes from −24.4 to +16.6 G, that is, the field reverses at the sensor. |

## Caveats

- **Hall sensor calibration.** It does not cancel: it enters both the coil fit and the sensor reading.
- **Residuals at z = 84–92 cm.** The fit residuals jump between neighbouring points there, which suggests a probe position error. The B/I = 2.93 G/A crossing at 69.5 cm is outside that region.
- **Coil current during the shots.** It was not measured. It is inferred from the scan, and the batteries sag by about 3% over a long series.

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
| `figures/` | Sensor board renders, the amplifier channel and HH driver schematics (exported from `kicad/`), shot 4931 with its averaging windows (`hall_shot_4931`) and the data figures (PDF and PNG). |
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
