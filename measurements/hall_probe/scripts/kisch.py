"""Minimal KiCad 7 schematic writer: place library symbols, draw wires, export with kicad-cli.

Coordinates are schematic millimetres (y down). Pins are looked up in the installed KiCad
libraries, so wires can be drawn between pin positions by name or number.
"""
import math
import uuid
from pathlib import Path

from sexp import parse

LIBDIR = Path('/usr/share/kicad/symbols')
_lib_cache = {}


def _uid():
    return str(uuid.uuid4())


def q(s):
    return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"') + '"'


def dump(x, ind=0):
    """S-expression to text (strings in the parsed tree lose their quotes, so quote non-keywords)."""
    if isinstance(x, list):
        return '(' + ' '.join(dump(y, ind + 1) for y in x) + ')'
    if isinstance(x, Quoted):
        return q(x)
    return x


class Quoted(str):
    pass


def _parse_lib(lib):
    if lib not in _lib_cache:
        text = (LIBDIR / f'{lib}.kicad_sym').read_text()
        # keep track of which atoms were quoted
        import re
        tokens = re.findall(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()"]+', text)
        stack, cur = [], []
        for t in tokens:
            if t == '(':
                stack.append(cur); cur = []
            elif t == ')':
                done = cur; cur = stack.pop(); cur.append(done)
            else:
                cur.append(Quoted(t[1:-1].replace('\\"', '"')) if t.startswith('"') else t)
        tree = cur[0]
        _lib_cache[lib] = {s[1]: s for s in tree[1:] if isinstance(s, list) and s and s[0] == 'symbol'}
    return _lib_cache[lib]


def _flatten(lib, name):
    """Return the symbol definition, with 'extends' resolved, renamed to lib:name."""
    syms = _parse_lib(lib)
    s = syms[name]
    ext = [x for x in s if isinstance(x, list) and x and x[0] == 'extends']
    if ext:
        base = _flatten(lib, ext[0][1])
        bname = base[1].split(':', 1)[1]
        props = {x[1]: x for x in s if isinstance(x, list) and x and x[0] == 'property'}
        out = [base[0], Quoted(f'{lib}:{name}')]
        for x in base[2:]:
            if isinstance(x, list) and x and x[0] == 'property' and x[1] in props:
                out.append(props[x[1]])
            elif isinstance(x, list) and x and x[0] == 'symbol':
                sub = list(x)
                sub[1] = Quoted(sub[1].replace(bname, name, 1))
                out.append(sub)
            else:
                out.append(x)
        return out
    out = list(s)
    out[1] = Quoted(f'{lib}:{name}')
    return out


def _pins(defn):
    pins = []

    def walk(x):
        if isinstance(x, list):
            if x and x[0] == 'pin':
                at = [y for y in x if isinstance(y, list) and y[0] == 'at'][0]
                nm = [y for y in x if isinstance(y, list) and y[0] == 'name'][0][1]
                num = [y for y in x if isinstance(y, list) and y[0] == 'number'][0][1]
                pins.append((str(num), str(nm), float(at[1]), float(at[2])))
            for y in x:
                walk(y)
    walk(defn)
    return pins


class Part:
    def __init__(self, pins):
        self.pins = pins

    def __getitem__(self, k):
        return self.pins[str(k)]


class Schematic:
    def __init__(self, project):
        self.project = project
        self.root = _uid()
        self.libs = {}
        self.items = []
        self.wire_pts = []
        self.npwr = 0

    def add(self, lib_id, ref, value, at, rot=0, mirror=None, fields=None, hide_value=False,
            show_ref=False, value_at=None, ref_at=None, value_justify=None):
        lib, name = lib_id.split(':')
        if lib_id not in self.libs:
            self.libs[lib_id] = _flatten(lib, name)
        defn = self.libs[lib_id]
        x0, y0 = at
        th = math.radians(rot)
        pins = {}
        for num, nm, px, py in _pins(defn):
            if mirror == 'y':      # mirror about the vertical axis
                px = -px
            if mirror == 'x':
                py = -py
            rx = px * math.cos(th) - py * math.sin(th)
            ry = px * math.sin(th) + py * math.cos(th)
            p = (round(x0 + rx, 2), round(y0 - ry, 2))
            pins[num] = p
            if nm not in ('~',) and nm not in pins:
                pins[nm] = p
        is_pwr = ref.startswith('#')
        vx, vy = value_at if value_at else (x0 + 2.54, y0)
        rx_, ry_ = ref_at if ref_at else (x0 + 2.54, y0 - 2.54)
        vj = value_justify or ('left' if not value_at else None)
        eff = lambda hide, just=None: ['effects', ['font', ['size', '1.27', '1.27']]] + \
            ([['justify', just]] if just else []) + (['hide'] if hide else [])
        sym = ['symbol', ['lib_id', Quoted(lib_id)], ['at', f'{x0:g}', f'{y0:g}', str(rot)]]
        if mirror:
            sym.append(['mirror', mirror])
        fa = str(rot) if rot in (90, 270) else '0'
        sym += [['unit', '1'], ['in_bom', 'yes'], ['on_board', 'yes'], ['dnp', 'no'], ['uuid', Quoted(_uid())],
                ['property', Quoted('Reference'), Quoted(ref), ['at', f'{rx_:g}', f'{ry_:g}', '0'], eff(not show_ref, 'left')],
                ['property', Quoted('Value'), Quoted(value), ['at', f'{vx:g}', f'{vy:g}', fa], eff(hide_value, vj)],
                ['property', Quoted('Footprint'), Quoted(''), ['at', f'{x0:g}', f'{y0:g}', '0'], eff(True)],
                ['property', Quoted('Datasheet'), Quoted(''), ['at', f'{x0:g}', f'{y0:g}', '0'], eff(True)]]
        for k, v in (fields or {}).items():
            sym.append(['property', Quoted(k), Quoted(v), ['at', f'{x0:g}', f'{y0:g}', '0'], eff(True)])
        for num, *_ in _pins(defn):
            sym.append(['pin', Quoted(num), ['uuid', Quoted(_uid())]])
        sym.append(['instances', ['project', Quoted(self.project),
                                  ['path', Quoted('/' + self.root), ['reference', Quoted(ref)], ['unit', '1']]]])
        self.items.append(sym)
        return Part(pins)

    def power(self, lib_id, at, value=None, rot=0, show=True, value_at=None):
        self.npwr += 1
        name = lib_id.split(':')[1]
        return self.add(lib_id, f'#PWR{self.npwr:02d}', value or name, at, rot=rot, hide_value=not show,
                        value_at=value_at or (at[0], at[1] - 4.3 if 'GND' not in name else at[1] + 4.5),
                        value_justify=None)

    def wire(self, *pts):
        for a, b in zip(pts[:-1], pts[1:]):
            a = (round(a[0], 2), round(a[1], 2)); b = (round(b[0], 2), round(b[1], 2))
            self.items.append(['wire', ['pts', ['xy', f'{a[0]:g}', f'{a[1]:g}'], ['xy', f'{b[0]:g}', f'{b[1]:g}']],
                               ['stroke', ['width', '0'], ['type', 'default']], ['uuid', Quoted(_uid())]])
            self.wire_pts.append((a, b))

    def junction(self, p):
        self.items.append(['junction', ['at', f'{p[0]:g}', f'{p[1]:g}'], ['diameter', '0'],
                           ['color', '0', '0', '0', '0'], ['uuid', Quoted(_uid())]])

    def text(self, s, at, size=1.27, justify='left', rot=0):
        self.items.append(['text', Quoted(s), ['exclude_from_sim', 'no'] if False else ['at', f'{at[0]:g}', f'{at[1]:g}', str(rot)],
                           ['effects', ['font', ['size', f'{size:g}', f'{size:g}']], ['justify', justify]],
                           ['uuid', Quoted(_uid())]])

    def label(self, s, at, rot=0):
        self.items.append(['label', Quoted(s), ['at', f'{at[0]:g}', f'{at[1]:g}', str(rot)],
                           ['fields_autoplaced'],
                           ['effects', ['font', ['size', '1.27', '1.27']], ['justify', 'left', 'bottom']],
                           ['uuid', Quoted(_uid())]])

    def _split_wires(self):
        """Split wires at every point where another wire ends or a junction sits, so KiCad connects them."""
        pts = set()
        for a, b in self.wire_pts:
            pts.add(a); pts.add(b)
        for it in self.items:
            if it[0] == 'junction':
                pts.add((round(float(it[1][1]), 2), round(float(it[1][2]), 2)))
        keep = [it for it in self.items if it[0] != 'wire']
        segs = []
        for a, b in self.wire_pts:
            inner = [p for p in pts if p not in (a, b) and (
                (a[0] == b[0] == p[0] and min(a[1], b[1]) < p[1] < max(a[1], b[1])) or
                (a[1] == b[1] == p[1] and min(a[0], b[0]) < p[0] < max(a[0], b[0])))]
            chain = sorted([a, b] + inner, key=lambda p: (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2)
            segs += list(zip(chain[:-1], chain[1:]))
        self.items = keep
        for a, b in segs:
            self.items.append(['wire', ['pts', ['xy', f'{a[0]:g}', f'{a[1]:g}'], ['xy', f'{b[0]:g}', f'{b[1]:g}']],
                               ['stroke', ['width', '0'], ['type', 'default']], ['uuid', Quoted(_uid())]])

    def save(self, path):
        self._split_wires()
        for d in self.libs.values():
            if not any(isinstance(x, list) and x and x[0] == 'pin_numbers' for x in d):
                d.insert(2, ['pin_numbers', 'hide'])
        tree = ['kicad_sch', ['version', '20230121'], ['generator', 'eeschema'], ['uuid', Quoted(self.root)],
                ['paper', Quoted('A3')], ['lib_symbols'] + list(self.libs.values())] + self.items + \
               [['sheet_instances', ['path', Quoted('/'), ['page', Quoted('1')]]]]
        Path(path).write_text(dump(tree) + '\n')
