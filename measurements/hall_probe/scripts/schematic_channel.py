"""Curated schematic of one channel of the Hall probe amplifier board (hpb_v2, channel X).

Values and connectivity follow hpb_v2.kicad_sch (checked against production/netlist.ipc).
Supply pins (+/-12 V) and decoupling, test points and the other two channels are left out.
"""
import sys
import schemdraw
import schemdraw.elements as elm

out = sys.argv[1] if len(sys.argv) > 1 else 'hall_channel_schematic'
schemdraw.config(fontsize=14, lw=1.0, font='DejaVu Sans')

with schemdraw.Drawing(show=False) as d:
    d.config(unit=1.6)
    yT, yB = 3.0, 0.0                   # reference leg (to IN-) and signal leg (to IN+)
    x0 = 7.2                            # start of the ladder
    P = 4.4                             # section pitch
    xs = [x0, x0 + P, x0 + 2 * P]       # start of each RC section
    Rv = [('2 kΩ', '1.5 nF', '1 nF'), ('10 kΩ', '220 pF', '150 pF'), ('49.9 kΩ', '47 pF', '33 pF')]

    # --- floating reference on the sense ground (TLV431, trimmed to the sensor's 2.5 V quiescent output)
    xr, yr = 0.0, yT + 4.0              # TLV431 cathode node
    ysg = yr - 2.8                      # sense-ground rail
    d += elm.Dot(open=True).at((xr - 1.4, yr + 1.8)).label('+12 V', loc='left')
    d += elm.Line().endpoints((xr - 1.4, yr + 1.8), (xr, yr + 1.8))
    d += elm.ResistorIEC().endpoints((xr, yr + 1.8), (xr, yr)).label('49.9 kΩ', loc='bottom', ofst=0.05)
    d += elm.Dot().at((xr, yr))
    d += elm.Zener().endpoints((xr, ysg), (xr, yr)).label('TLV431', loc='top', ofst=0.1)
    xt = xr + 2.3
    d += elm.Line().endpoints((xr, yr), (xt, yr))
    d += elm.Dot().at((xt, yr))
    d += elm.ResistorIEC().endpoints((xt, yr), (xt, yr - 0.9)).label('49.9 kΩ', loc='bottom', ofst=0.05)
    d += (pot := elm.PotentiometerIEC().endpoints((xt, yr - 0.9), (xt, yr - 1.9)).flip().label('10 kΩ', loc='bottom', ofst=0.05))
    d += elm.ResistorIEC().endpoints((xt, yr - 1.9), (xt, ysg)).label('49.9 kΩ', loc='bottom', ofst=0.05)
    d += elm.Line().endpoints(pot.tap, (xr + 0.12, pot.tap[1]))
    d += elm.Label().at((xr + 1.5, pot.tap[1] + 0.25)).label("REF", fontsize=11)
    xf = xt + 2.4
    d += elm.ResistorIEC().endpoints((xt, yr), (xf, yr)).label('1 kΩ', loc='top', ofst=0.05)
    d += elm.Dot().at((xf, yr))
    d += elm.Capacitor().endpoints((xf, yr), (xf, ysg)).label('1 µF', loc='bottom', ofst=0.05)
    d += elm.Line().endpoints((xr - 1.4, ysg), (xf, ysg))
    d += elm.Dot(open=True).at((xr - 1.4, ysg)).label('SGND', loc='left')
    for xx in (xr, xt):
        d += elm.Dot().at((xx, ysg))
    # reference leg into the ladder
    d += elm.Line().endpoints((xf, yr), (xf + 1.3, yr))
    d += elm.Line().endpoints((xf + 1.3, yr), (xf + 1.3, yT))
    d += elm.Line().endpoints((xf + 1.3, yT), (x0, yT))
    # signal from the sensor cable
    d += elm.Dot(open=True).at((xr - 1.4, yB)).label('SIG', loc='left')
    d += elm.Line().endpoints((xr - 1.4, yB), (x0, yB))

    # --- ladder: three RC sections on both legs
    for x, (R, Cg, Cx) in zip(xs, Rv):
        x2 = x + 1.9
        d += elm.ResistorIEC().endpoints((x, yT), (x2, yT)).label(R, loc='top', ofst=0.05)
        d += elm.ResistorIEC().endpoints((x, yB), (x2, yB)).label(R, loc='bottom', ofst=0.05)
        xn = x2 + 0.5
        d += elm.Line().endpoints((x2, yT), (x + P, yT))
        d += elm.Line().endpoints((x2, yB), (x + P, yB))
        d += elm.Dot().at((xn, yT)); d += elm.Dot().at((xn, yB))
        d += elm.Capacitor().endpoints((xn, yT), (xn, yT + 1.1)).label(Cg, loc='bottom', ofst=0.05)
        d += elm.Ground().at((xn, yT + 1.1)).theta(180)
        d += elm.Capacitor().endpoints((xn, yB), (xn, yB - 1.1)).label(Cg, loc='bottom', ofst=0.05)
        d += elm.Ground().at((xn, yB - 1.1))
        d += elm.Capacitor().endpoints((xn, yT), (xn, yB)).label(Cx, loc='bottom', ofst=0.05)

    # --- instrumentation amplifier: IN- on the reference leg, IN+ on the signal leg
    xa = xs[-1] + P
    ym = (yT + yB) / 2
    d += (op := elm.Opamp(leads=False).at((xa + 2.2, ym)).anchor('center').right())
    for yleg, pin in ((yT, op.in1), (yB, op.in2)):
        d += elm.Line().endpoints((xa, yleg), (xa + 0.5, yleg))
        d += elm.Line().endpoints((xa + 0.5, yleg), (xa + 0.5, pin[1]))
        d += elm.Line().endpoints((xa + 0.5, pin[1]), pin)
    d += elm.Label().at((op.center[0], op.center[1] + 2.0)).label('INA823, G = 11', fontsize=13)
    d += elm.Label().at((op.center[0], op.center[1] + 1.45)).label('(R$_G$ = 10 kΩ)', fontsize=12)
    d += elm.Line().at(op.n1).down(0.6)
    d += elm.Ground()
    d += elm.Label().at((op.n1[0] + 0.45, op.n1[1] - 0.3)).label("Ref", fontsize=12)
    d += elm.Line().at(op.out).right(0.35)
    d += elm.ResistorIEC().right(1.7).label('49.9 Ω', loc='top', ofst=0.05)
    d += elm.Dot(open=True).label('Out', loc='right')
    d.save(out + '.svg')
    d.save(out + '.pdf')
    d.save(out + '.png', dpi=300)
print('saved', out)
