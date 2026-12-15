"""Q-REX bias coils: refit the uniform-J model to the DC scan, then give the bias field and the Hall sensor position
in shots 4930/4931. Follows jtpaquet/Hall-probe-paper (data/bias_field_scan/fit_bias_field.py, Sec. 5 of the paper).

Run from anywhere:  python measurements/bias_coils/bias_field_analysis.py
Inputs: bias_field_points.csv (DC scan, 230 shots, field from the three Hall channels through the full calibration
matrix, copied from Hall-probe-paper) and ../shots/493[01]_*.csv (hs_y, the y channel alone).

1. Fit. Each coil is a rectangle Rin <= r <= Rout, |z| between the measured inner and outer faces, carrying N*I with
   uniform J. Rout (circumference) and the faces (ruler) are fixed. Free: radial width w, effective turns N and the
   offset z0 of the coil-pair midplane from the nominal midplane (probe z = 60 cm). Closed-form on-axis field.
2. Shot field. The scan had a 0.25 ohm shunt in series. The shots had the same circuit (5 batteries, coils, 2 ohm
   series resistor, 0.2 ohm protection resistor) without it, so the 5-battery field is raised by R / (R - 0.25).
   I_eq is the current on the shunt scale that gives this field with the fitted N (only N*I enters the field).
3. Sensor position. |B| of the three channels before the RMF turns on is the vacuum field at the sensor (from the
   paper; the CSVs here only hold hs_y). It fixes the sensor's distance from the midplane on the B/I(z) curve.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, brentq

here = Path(__file__).resolve().parent
mu0 = 4e-7 * np.pi

# ---- Fixed geometry [cm], ruler and circumference
z_in, z_out = 24.2175, 26.20               # inner and outer faces of each coil, from the coil-pair midplane
R_out = 109.0 / (2 * np.pi)                # bottom-coil circumference 109.0 cm
R_shunt, V_bat = 0.25, 12.7                # ohm; V per battery, open circuit, ASSUMED (not recorded)
B_sensor_3ch = {4930: 25.5, 4931: 25.6}    # G, |B| of the three channels, bias phase (Hall-probe-paper, plot_shot_4931.py)


def B_per_I(z, w, N, z0):
    """On-axis Bz per ampere [G/A] at z [cm] from the nominal midplane, uniform J = N I / (w h) in each coil."""
    R_in, s = R_out - w, z - z0
    F = lambda u: u * np.log((R_out + np.hypot(R_out, u)) / (R_in + np.hypot(R_in, u)))
    return 1e2 * 1e4 * mu0 * N / (2 * w * (z_out - z_in)) * (F(z_out - s) - F(z_in - s) + F(-z_in - s) - F(-z_out - s))


# ---- 1. Fit the DC scan
d = np.genfromtxt(here / "bias_field_points.csv", delimiter=",", names=True)
nb, z, I, B = d["batteries"], d["z_cm"], d["I_A"], d["B_axial_G"]
BI = B / I

fits = {}
for label, use in (("all 5 series", nb > 0), ("1 to 4 batteries", nb < 5)):
    res = least_squares(lambda p: B_per_I(z[use], *p) - BI[use], x0=(1.7, 168, -0.4))
    w, N, z0 = res.x
    rms = np.sqrt(np.mean(res.fun**2))
    cov = np.linalg.inv(res.jac.T @ res.jac) * rms**2 * use.sum() / (use.sum() - 3)
    fits[label] = res.x
    print(f"fit, {label:17s}: w = {w:.2f} +- {cov[0, 0]**0.5:.2f} cm (r = {R_out - w:.2f}-{R_out:.2f} cm, "
          f"mean radius {R_out - w / 2:.2f} cm), N = {N:.1f} +- {cov[1, 1]**0.5:.1f} (fit) +- {0.04 * N:.0f} (shunt), "
          f"z0 = {z0:.2f} +- {cov[2, 2]**0.5:.2f} cm (probe z = {60 + z0:.2f} cm), rms {rms:.3f} G/A, "
          f"B/I(centre) = {B_per_I(z0, *res.x):.3f} G/A")
p = fits["all 5 series"]
centre = B_per_I(p[2], *p)

# Solver geometry: r = 15.60-17.35 cm, z = +-(24.22-26.20) cm, N = 169.
w_s, N_s = 1.75, 169.0
BI_s = B_per_I(0, w_s, N_s, 0)
print(f"solver coils (w = {w_s:.2f} cm, N = {N_s:.0f}): B/I(centre) = {BI_s:.3f} G/A")

# ---- 2. Bias field during the shots
q5 = nb == 5
I5 = I[q5].mean()
B5 = np.mean(B[q5 & (abs(z - p[2]) < 6)] / B_per_I(z[q5 & (abs(z - p[2]) < 6)], *p)) * centre
R5 = 5 * np.array([V_bat, V_bat - 0.3, V_bat + 0.3]) / I5          # total resistance with the shunt [ohm]
gain = R5 / (R5 - R_shunt)
B_shot = B5 * gain
I_eq = B_shot[0] / BI_s
print(f"5-battery scan: I = {I5:.3f} A, centre field {B5:.2f} G (B/I over the fit {B5 / (I5 * centre):.3f}), "
      f"R = {R5[0]:.2f} ohm -> without the shunt x{gain[0]:.4f}")
print(f"bias field at the centre during the shots: {B_shot[0]:.2f} G (V_bat +-0.3 V: {B_shot[2]:.2f}-{B_shot[1]:.2f} G)"
      f" -> solver I_coil = {I_eq:.3f} A with N = {N_s:.0f}")

# ---- 3. Hall sensor position and hs_y in shots 4930/4931
for f in sorted((here.parent / "shots").glob("493[01]_*.csv")):
    s = np.genfromtxt(f, delimiter=",", names=True)
    t, hs = s["t_s"], s["hs_y"]
    offset = hs[t < 0.015].mean()                          # before the bias coils turn on
    vac = hs[(t > 0.04) & (t < 0.08)].mean() - offset      # bias on, RMF off (RMF enable at ~90 ms)
    pl = hs[(t > 0.2) & (t < 0.38)].mean() - offset        # RMF on, steady plasma
    n = int(f.name[:4])
    Bs = B_sensor_3ch[n]
    dz = lambda target: brentq(lambda x: B_per_I(p[2] + x, *p) - target, 0, 22)
    print(f"shot {n}: hs_y vacuum {vac:+.2f} G, with plasma {pl:+.2f} G (change {pl - vac:+.1f} G); "
          f"three channels {Bs} G -> B/I = {Bs / I_eq:.3f} G/A -> {dz(Bs / I_eq):.1f} cm from the midplane on the fit, "
          f"on the axis")

# Same, read off the measured 5-battery curve raised by the shunt gain, on each side of the midplane.
q = q5 & (abs(z) < 24)
for side in (-1, 1):
    m = q & (side * (z - p[2]) > 0)
    o = np.argsort(abs(z[m] - p[2]))
    print(f"  measured 5-battery curve, {'below' if side < 0 else 'above'} the midplane: "
          f"{np.interp(B_sensor_3ch[4931], B[m][o] * gain[0], abs(z[m] - p[2])[o]):.1f} cm")
