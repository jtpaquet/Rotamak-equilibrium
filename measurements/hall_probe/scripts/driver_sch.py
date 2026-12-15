"""KiCad schematic of the Helmholtz-coil AC driver (from HH_driver_5_turns_square.asc).

Usage: python driver_sch.py <out_dir>
Class-AB complementary source follower: IRF530 high side, IRF9530 low side, gates biased by
2.1k / 600R / 2k from +V to ground, signal coupled to each gate through 100n + 50R, output
AC-coupled to the HH pair with the 1R current shunt to ground.
"""
import sys
from pathlib import Path

from kisch import Schematic

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
G = 2.54
OX, OY = 10, 6          # grid offset of the whole drawing


def P(x, y):
    return ((x + OX) * G, (y + OY) * G)


s = Schematic('hh_driver')


def R(ref, val, x, y, horiz=False, lib='Device:R'):
    if horiz:
        return s.add(lib, ref, val, P(x, y), rot=90, value_at=(P(x, y)[0], P(x, y)[1] - 2.3 * G / 1.6),
                     value_justify=None)
    return s.add(lib, ref, val, P(x, y), value_at=(P(x, y)[0] + 1.0 * G, P(x, y)[1]), value_justify='left')


W = lambda *pts: s.wire(*[P(*p) for p in pts])
J = lambda x, y: s.junction(P(x, y))

# signal source
v1 = s.add('Simulation_SPICE:VSIN', 'V1', 'generator', P(6, 26), value_at=(P(6, 26)[0] - 1.6 * G, P(6, 26)[1]),
           value_justify='right')
s.power('power:GND', P(6, 28), show=False)
W((6, 24), (6, 22), (12, 22)); J(12, 22)
W((12, 16), (12, 32))

# gate coupling, upper (n-channel) and lower (p-channel) branches
for y, c, r in ((16, 'C1', 'R5'), (32, 'C3', 'R7')):
    R(c, '100 nF', 15, y, horiz=True, lib='Device:C')
    R(r, '50 Ω', 19, y, horiz=True)
    W((12, y), (13.5, y)); W((16.5, y), (17.5, y)); W((20.5, y), (25, y))
J(23, 16); J(23, 32)

# gate bias divider: +V - 2.1k - A - 600R - B - 2k - GND
R('R1', '2.1 kΩ', 23, 10)
W((23, 11.5), (23, 16))
pot = s.add('Device:R_Potentiometer', 'RV1', '600 Ω', P(23, 24),
            value_at=(P(23, 24)[0] - 1.0 * G, P(23, 24)[1]), value_justify='right')
W((23, 16), (23, 22.5)); W((23, 25.5), (23, 32))
W((24.5, 24), (24.5, 27), (23, 27)); J(23, 27)
R('R3', '2 kΩ', 23, 37)
W((23, 32), (23, 35.5))
s.power('power:GND', P(23, 38.5), show=False)

# output stage
m1 = s.add('Transistor_FET:IRF540N', 'Q1', 'IRF530', P(27, 16), value_at=(P(27, 16)[0] + 2.0 * G, P(27, 16)[1]), value_justify='left')
m2 = s.add('Transistor_FET:IRF9540N', 'Q2', 'IRF9530', P(27, 32), mirror='x',
           value_at=(P(27, 32)[0] + 2.0 * G, P(27, 32)[1]), value_justify='left')
W((23, 8.5), (23, 6), (28, 6)); J(28, 6)
W((28, 14), (28, 6), (28, 4.5))
R('R2', '3.6 Ω', 28, 3)
s.power('power:VCC', P(28, 1.5), value='+60 V')
W((28, 18), (28, 30)); J(28, 24)
W((28, 34), (28, 35.5))
R('R4', '3.6 Ω', 28, 37)
s.power('power:GND', P(28, 38.5), show=False)

# load: DC block, Helmholtz pair, current shunt
R('C2', '4.1 µF', 34, 24, horiz=True, lib='Device:C')
W((28, 24), (32.5, 24)); W((35.5, 24), (38, 24), (38, 25.5))
R('L1', 'HH pair', 38, 27, lib='Device:L')
W((38, 28.5), (38, 30.5)); J(38, 29.5)
R('R6', '1 Ω', 38, 32)
W((38, 33.5), (38, 34.5))
s.power('power:GND', P(38, 34.5), show=False)
W((38, 29.5), (42, 29.5))
s.text('to DAQ (I)', P(42.4, 29.5))

s.save(out / 'hh_driver.kicad_sch')
print('saved', out / 'hh_driver.kicad_sch')
