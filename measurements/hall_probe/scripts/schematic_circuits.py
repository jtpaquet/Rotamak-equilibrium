"""DC measurement circuits: (a) Helmholtz-coil calibration, (b) rotamak bias coils.

Usage: python schematic_circuits.py <out_basename>
"""
import sys

import schemdraw
import schemdraw.elements as elm

out = sys.argv[1]
schemdraw.config(fontsize=10, lw=1.0, font='DejaVu Sans')


def daq_taps(d, sh):
    """Shunt voltage to the DAQ: two leads up to a labelled pair of terminals."""
    for anchor, lab in ((sh.start, '$V_r$ +'), (sh.end, '−')):
        d += elm.Line().at(anchor).up(0.8)
        d += elm.Dot(open=True).label(lab, loc='top', fontsize=9)
    xm = (sh.start[0] + sh.end[0]) / 2
    d += elm.Label().at((xm, sh.start[1] + 1.55)).label('DAQ AI', fontsize=9)


def relay_drive(d, rl, lab='DAQ DO P0.0'):
    d += elm.Arrow().at((rl.center[0], rl.center[1] + 1.2)).down(0.85)
    d += elm.Label().at((rl.center[0], rl.center[1] + 1.45)).label(lab, fontsize=9)


H = 3.0
with schemdraw.Drawing(show=False) as d:
    # (a) Helmholtz calibration
    d += (s := elm.SourceV().at((0, 0)).up(H).label('DC supply\n1–15 V', loc='top', ofst=0.2))
    d += elm.Line().right(0.8)
    d += (rl := elm.Switch().right(1.6).label('relay', loc='bottom'))
    d += elm.Line().right(0.8)
    d += elm.Inductor2(loops=4).down(H).label('HH coil\n+ probe', loc='bottom', ofst=0.15)
    d += elm.Line().left(0.8)
    d += (sh := elm.ResistorIEC().left(1.6).label('0.5 Ω', loc='bottom'))
    d += elm.Line().to((0, 0))
    daq_taps(d, sh)
    relay_drive(d, rl)

    # (b) rotamak bias coils
    x0 = 7.0
    d += (b := elm.BatteryCell().at((x0, 0)).up(H).label('5 × 12 V', loc='top', ofst=0.2))
    d += elm.ResistorIEC().right(1.6).label('0.2 Ω', loc='top')
    d += (rl2 := elm.Switch().right(1.6).label('relay', loc='bottom'))
    d += elm.ResistorIEC().right(1.6).label('2 Ω', loc='top')
    d += elm.Inductor2(loops=4).down(H).label('bias coils\n(2 in series)', loc='bottom', ofst=0.15)
    d += elm.Line().left(1.0)
    d += (sh2 := elm.ResistorIEC().left(1.6).label('0.25 Ω', loc='bottom'))
    d += elm.Line().to((x0, 0))
    daq_taps(d, sh2)
    relay_drive(d, rl2, 'shot sequence')

    d.save(out + '.svg')
    d.save(out + '.pdf')
    d.save(out + '.png', dpi=200)
print('saved', out)
