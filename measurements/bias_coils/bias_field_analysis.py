"""Q-REX bias coils: refit the uniform-J model to the DC scan, then infer the Hall sensor position in shots 4930/4931.

Run from anywhere:  python measurements/bias_coils/bias_field_analysis.py
Inputs: Battery_summary.csv (DC scan, shots 4949-5178) and ../shots/493[01]_*.csv (hs_y before the RMF turns on).

1. Fit. Each coil is a rectangle Rin <= r <= Rout, |z| between the measured inner and outer faces, carrying N*I with
   uniform J. Rout (circumference) and the faces (ruler) are fixed. Free: radial width t, effective turns N and the
   coil-pair midplane z_mid on the probe scale. The on-axis field of a thick coil is exact in closed form.
2. Shot current. The DC scan had a 0.25 ohm shunt in series. The shots had the same circuit (5 batteries, coil,
   2 ohm series resistor, 0.2 ohm protection resistor) without the shunt, so I_shot = I_scan * R / (R - 0.25).
3. Sensor position. |hs_y| before the RMF turns on is the vacuum field at the sensor. Dividing by I_shot gives B/I,
   which fixes the sensor's distance from the midplane on the measured B/I(z) curve (sensor on the axis).
"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, brentq

here = Path(__file__).resolve().parent
mu0 = 4e-7 * np.pi

# ---- Fixed geometry (ruler and circumference, see Q-REX_bias_coils_uniform_J.pdf, section 2) [m]
z_in, z_out = 0.4843 / 2, 0.5240 / 2       # inner and outer faces of each coil, from the coil-pair midplane
R_out = 1.090 / (2 * np.pi)                # bottom-coil circumference 109.0 cm

def coil_axis(u, R_in, R_out):
    """Antiderivative in u (axial distance from the field point to a face) of the on-axis field of a thick coil."""
    return u * np.log((R_out + np.hypot(R_out, u)) / (R_in + np.hypot(R_in, u)))

def B_per_I(zp, t, N, z_mid):
    """On-axis Bz per ampere [G/A] at probe position zp [m] for the coil pair, uniform J = N I / (t h) in each."""
    R_in, hc, s = R_out - t, z_out - z_in, zp - z_mid
    B = 0.0
    for z1, z2 in ((z_in, z_out), (-z_out, -z_in)):
        B += coil_axis(z2 - s, R_in, R_out) - coil_axis(z1 - s, R_in, R_out)
    return 1e4 * mu0 * N / (t * hc) / 2 * B

# ---- 1. Fit the DC scan
d = np.genfromtxt(here / "Battery_summary.csv", delimiter=",", names=True, dtype=None, encoding=None)
series = np.array([int(f.split()[0]) for f in d["folder"]])
zp, BI, sBI = d["z"] / 100, d["B_per_I_G_per_A"], d["B_per_I_std_G_per_A"]

fits = {}
for label, use in (("all 5 series", series > 0), ("without 5 batteries", series < 5)):
    res = least_squares(lambda p: (B_per_I(zp[use], *p) - BI[use]) / sBI[use], x0=(0.017, 160, 0.60))
    t, N, z_mid = res.x
    cov = np.linalg.inv(res.jac.T @ res.jac) * np.sum(res.fun**2) / (use.sum() - 3)
    rms = np.sqrt(np.mean((B_per_I(zp[use], *res.x) - BI[use]) ** 2))
    fits[label] = res.x
    print(f"fit, {label:20s}: t = {100 * t:.2f} +- {100 * np.sqrt(cov[0, 0]):.2f} cm (R_in = {100 * (R_out - t):.2f} cm), "
          f"N = {N:.1f}, midplane on probe scale z_mid = {100 * z_mid:.2f} +- {100 * np.sqrt(cov[2, 2]):.2f} cm, "
          f"B/I(centre) = {B_per_I(z_mid, *res.x):.3f} G/A, chi2/dof = {np.sum(res.fun**2) / (use.sum() - 3):.1f}, "
          f"rms {rms:.3f} G/A")

# Midplane from the data alone: the minimum of a parabola through the five lowest central points of each series.
zmins = []
for s in range(1, 6):
    m = (series == s) & (np.abs(zp - 0.60) < 0.1)          # the dip between the coils (z = 50-70 cm)
    i0 = np.argsort(BI[m])[:5]
    c = np.polyfit(zp[m][i0], BI[m][i0], 2)
    zmins.append(-c[1] / (2 * c[0]))
print(f"midplane from the minimum of B/I, series 1-5: {', '.join(f'{100 * v:.1f}' for v in zmins)} cm "
      f"(mean {100 * np.mean(zmins):.2f} cm)")

# Solver geometry (rounded, as in the PDF recipe): r = 15.60-17.35 cm, z = +-(24.22-26.20) cm, N = 163.
t_s, N_s = 0.0175, 163.0
print(f"solver coils (t = {100 * t_s:.2f} cm, N = {N_s:.0f}): B/I(centre) = {B_per_I(0, t_s, N_s, 0):.3f} G/A")

# ---- 2. Coil current during the shots
I_scan = d["I_avg_A"][series == 5].mean()                  # 5 batteries, with the shunt
V_bat = np.array([12.6, 13.0])                             # rested lead-acid EMF range per battery [V]
R_scan = 5 * V_bat / I_scan                                # total circuit resistance during the scan [ohm]
gain = R_scan / (R_scan - 0.25)                            # removing the 0.25 ohm shunt
I_shot = I_scan * gain.mean()
dI = I_shot * np.hypot(np.ptp(gain) / 2 / gain.mean(),     # battery EMF
                       np.ptp(d["I_avg_A"][series == 5]) / 2 / I_scan)   # sag of the 5-battery current over the scan
print(f"5-battery scan: I = {I_scan:.3f} A (range {d['I_avg_A'][series == 5].min():.2f}-"
      f"{d['I_avg_A'][series == 5].max():.2f} A), R = {R_scan[0]:.2f}-{R_scan[1]:.2f} ohm -> "
      f"without the shunt x{gain[0]:.4f}-{gain[1]:.4f}: I_shot = {I_shot:.2f} +- {dI:.2f} A")
print(f"vacuum field at the centre during the shots: {B_per_I(0, t_s, N_s, 0) * I_shot:.1f} G "
      f"(DC scan with the shunt: {B_per_I(0, t_s, N_s, 0) * I_scan:.1f} G)")

# ---- 3. Hall sensor position in shots 4930/4931
B_sensor = []
for f in sorted((here.parent / "shots").glob("493[01]_*.csv")):
    s = np.genfromtxt(f, delimiter=",", names=True)
    t, hs = s["t_s"], s["hs_y"]
    offset = hs[t < 0.015].mean()                          # before the bias coils turn on
    vac = hs[(t > 0.04) & (t < 0.08)].mean() - offset      # bias on, RMF off (RMF enable at ~90 ms)
    pl = hs[(t > 0.2) & (t < 0.38)].mean() - offset        # RMF on, steady plasma
    B_sensor.append(abs(vac))
    print(f"shot {f.name[:4]}: hs_y offset {offset:.2f} G, vacuum {vac:+.2f} G, with plasma {pl:+.2f} G "
          f"(change {pl - vac:+.1f} G)")
B_s = np.mean(B_sensor)
BI_s = B_s / I_shot
dBI = BI_s * np.hypot(dI / I_shot, 0.1 / B_s)

t_a, N_a, z_mid_a = fits["all 5 series"]
dz = lambda target: brentq(lambda x: B_per_I(z_mid_a + x, t_a, N_a, z_mid_a) - target, 0, 0.22)
dz0, dz_lo, dz_hi = dz(BI_s), dz(BI_s - dBI), dz(BI_s + dBI)
print(f"sensor: |B| = {B_s:.2f} G, B/I = {BI_s:.3f} +- {dBI:.3f} G/A -> {100 * dz0:.1f} cm from the midplane "
      f"(range {100 * dz_lo:.1f}-{100 * dz_hi:.1f} cm), on the axis. Inside the vessel this is the only solution.")

# Same, read directly off the measured curve (weighted mean of the series), on each side of the midplane.
zu = np.unique(zp)
BIm = np.array([np.average(BI[zp == v], weights=sBI[zp == v] ** -2) for v in zu])
for side, sel in (("below", zu < z_mid_a - 0.02), ("above", zu > z_mid_a + 0.02)):
    zz, bb = zu[sel], BIm[sel]
    zz, bb = (zz[::-1], bb[::-1]) if side == "below" else (zz, bb)
    k = np.argmax(bb > BI_s)                               # first point past the target, walking away from the midplane
    zx = np.interp(BI_s, bb[k - 1:k + 1], zz[k - 1:k + 1])
    print(f"  measured curve, {side} the midplane: probe z = {100 * zx:.1f} cm ({100 * abs(zx - z_mid_a):.1f} cm from it)")
