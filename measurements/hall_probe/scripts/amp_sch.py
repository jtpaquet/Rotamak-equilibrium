"""KiCad schematic of one Hall probe amplifier channel (curated from hpb_v2).

Usage: python amp_sch.py <out_dir>
TLV431 reference floating on SGND with its trim divider and 1k/1u filter (reference leg),
three-section differential RC ladder on the reference and signal legs, INA823 (G = 11).
The INA823 uses KiCad's AD8421 symbol (same function, different pinout).
"""
import sys
from pathlib import Path

from kisch import Schematic

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
G = 2.54
OX, OY = 8, 4
P = lambda x, y: ((x + OX) * G, (y + OY) * G)
s = Schematic('hpb_channel')
W = lambda *pts: s.wire(*[P(*p) for p in pts])
J = lambda x, y: s.junction(P(x, y))


def part(lib, ref, val, x, y, rot=0, side='right', **kw):
    px, py = P(x, y)
    if rot == 90:      # horizontal two-pin part: value above or below
        dy = -1.45 * G if side != 'below' else 1.45 * G
        return s.add(lib, ref, val, (px, py), rot=90, value_at=(px, py + dy), value_justify=None, **kw)
    dx = 1.0 * G if side == 'right' else -1.0 * G
    return s.add(lib, ref, val, (px, py), rot=rot, value_at=(px + dx, py),
                 value_justify='left' if side == 'right' else 'right', **kw)


# ---- reference: +12V - 49.9k - K; TLV431 K/A between K and SGND; divider sets REF
s.power('power:+12V', P(6, 4), value='+12 V')
part('Device:R', 'R110', '49.9 kΩ', 6, 5.5, side='left')
W((6, 7), (6, 10)); J(6, 8)
s.add('Reference_Voltage:TL431DBZ', 'U102', 'TLV431', P(6, 11), rot=90, hide_value=True)
s.text('TLV431', P(7.2, 11.3))
W((6, 12), (6, 18))
W((6, 8), (2, 8))
part('Device:R', 'R111', '49.9 kΩ', 2, 9.5, side='left')
part('Device:R_Potentiometer', 'RV101', '10 kΩ', 2, 12.5, side='left')
part('Device:R', 'R112', '49.9 kΩ', 2, 15.5, side='left')
W((2, 17), (2, 18))
W((3.5, 12.5), (4, 12.5), (4, 11), (5, 11))
# reference filter
W((6, 8), (7.5, 8))
part('Device:R', 'R113', '1 kΩ', 9, 8, rot=90)
W((10.5, 8), (15, 8)); J(12, 8)
part('Device:C', 'C111', '1 µF', 12, 13)
W((12, 8), (12, 11.5)); W((12, 14.5), (12, 18))
W((0, 18), (12, 18)); J(2, 18); J(6, 18)
s.text('SGND', P(-0.4, 18), justify='right')
W((15, 8), (15, 24), (16.5, 24))

# ---- signal input
TOP, BOT = 24, 34
W((0, BOT), (16.5, BOT))
s.text('SIG', P(-0.4, BOT), justify='right')

# ---- three-section differential RC ladder
secs = [('2 kΩ', '1.5 nF', '1 nF'), ('10 kΩ', '220 pF', '150 pF'), ('49.9 kΩ', '47 pF', '33 pF')]
for k, (rv, cg, cx) in enumerate(secs):
    xs = 16 + 8 * k
    xn = xs + 5
    for y, side in ((TOP, 'above'), (BOT, 'below')):
        part('Device:R', f'R{k}{y}', rv, xs + 2, y, rot=90, side=side)
        nxt = xs + 8.5 if k < 2 else 39
        W((xs + 3.5, y), (nxt, y)); J(xn, y)
    part('Device:C', f'CT{k}', cg, xn, TOP - 3.5)
    W((xn, TOP - 2), (xn, TOP))
    s.power('power:GND', P(xn, TOP - 5), rot=180, show=False)
    part('Device:C', f'CX{k}', cx, xn, (TOP + BOT) / 2)
    W((xn, TOP), (xn, 27.5)); W((xn, 30.5), (xn, BOT))
    part('Device:C', f'CB{k}', cg, xn, BOT + 3.5)
    W((xn, BOT), (xn, BOT + 2))
    s.power('power:GND', P(xn, BOT + 5), show=False)

# ---- instrumentation amplifier: reference leg to IN-, signal leg to IN+
xa, ym = 49, 29
s.add('Amplifier_Instrumentation:AD8421', 'U101', 'INA823', P(xa, ym), hide_value=True)
s.text('INA823', P(xa + 2.5, ym - 4.0))
s.text('G = 11', P(xa + 2.5, ym - 3.0))
W((39, TOP), (45, TOP), (45, 27))
W((39, BOT), (45, BOT), (45, 31))
s.add('Device:R_Small', 'R107', '10 kΩ', P(44, 29), value_at=(P(44, 29)[0] - 0.6 * G, P(44, 29)[1]),
      value_justify='right')
W((45, 28), (44, 28)); W((45, 30), (44, 30))
s.power('power:+12V', P(48, 26), value='+12 V')
s.power('power:-12V', P(48, 32), value='−12 V', rot=180, value_at=(P(48, 32)[0], P(48, 32)[1] + 4.3))
s.power('power:GND', P(50, 32), show=False)
W((53, ym), (54, ym))
part('Device:R', 'R108', '49.9 Ω', 55.5, ym, rot=90)
W((57, ym), (59, ym))
s.text('Out', P(59.4, ym))

s.save(out / 'hpb_channel.kicad_sch')
print('saved')
