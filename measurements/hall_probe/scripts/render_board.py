"""3D render of a KiCad board (copper, mask, silkscreen, STEP models), KiCad-viewer style, without KiCad.

python render_board.py board.kicad_pcb out_prefix [models_dir ...]
"""
import sys, os, glob
import numpy as np
import pyvista as pv
from sexp import parse, find, first

from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorType
from OCP.TDF import TDF_ChildIterator
from OCP.Quantity import Quantity_Color
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location

pcb_file, out = sys.argv[1], sys.argv[2]
model_dirs = sys.argv[3:]
board = parse(open(pcb_file).read())
T = 1.6                                    # board thickness [mm]
f = lambda v: float(v)

# ---------------------------------------------------------------- 2D helpers (PCB coords, y down)
def rot(px, py, deg):
    """KiCad rotation (degrees, counter-clockwise on screen with y down)."""
    a = np.radians(deg)
    return px * np.cos(a) + py * np.sin(a), -px * np.sin(a) + py * np.cos(a)

def circle_pts(cx, cy, r, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]

def stadium(w, h, r, n=12):
    """Rounded rectangle centred at 0, corner radius r."""
    r = min(r, w / 2, h / 2)
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
                       (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        t = np.radians(np.linspace(a0, a0 + 90, n))
        pts += list(zip(cx + r * np.cos(t), cy + r * np.sin(t)))
    return np.array(pts)

def capsule(x1, y1, x2, y2, w, n=10):
    d = np.array([x2 - x1, y2 - y1]); L = np.hypot(*d)
    a = np.degrees(np.arctan2(d[1], d[0])) if L > 0 else 0
    pts = []
    for (cx, cy), a0 in (((x2, y2), a - 90), ((x1, y1), a + 90)):
        t = np.radians(np.linspace(a0, a0 + 180, n))
        pts += list(zip(cx + w / 2 * np.cos(t), cy + w / 2 * np.sin(t)))
    return np.array(pts)

def prism(pts, z0, h):
    """Extruded simple polygon (PCB coords) between z0 and z0 + h, in 3D coords (y up)."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return None
    P = np.c_[pts[:, 0], -pts[:, 1], np.full(len(pts), z0)]
    poly = pv.PolyData(P, faces=np.r_[len(P), np.arange(len(P))]).triangulate()
    return poly.extrude((0, 0, h), capping=True).triangulate()

# ---------------------------------------------------------------- board outline (lines only here)
edges = [((f(c[1][1]), f(c[1][2])), (f(c[2][1]), f(c[2][2])))
         for c in find(board, 'gr_line') if first(c, 'layer')[1] == 'Edge.Cuts']
loop = [edges[0][0], edges[0][1]]; rest = edges[1:]
while rest:
    for i, (a, b) in enumerate(rest):
        if np.allclose(a, loop[-1]): loop.append(b); rest.pop(i); break
        if np.allclose(b, loop[-1]): loop.append(a); rest.pop(i); break
    else:
        raise RuntimeError('open outline')
outline = np.array(loop[:-1])

# ---------------------------------------------------------------- pads, drills
pads, drills = [], []                      # (polygon, is_smd), (x, y, r, plated)
for fp in find(board, 'footprint'):
    fx, fy = f(first(fp, 'at')[1]), f(first(fp, 'at')[2])
    fa = f(first(fp, 'at')[3]) if len(first(fp, 'at')) > 3 else 0.0
    for p in find(fp, 'pad'):
        kind, shape = p[2], p[3]
        at = first(p, 'at'); px, py = f(at[1]), f(at[2]); pa = f(at[3]) if len(at) > 3 else fa
        gx, gy = rot(px, py, fa); gx += fx; gy += fy
        w, h = f(first(p, 'size')[1]), f(first(p, 'size')[2])
        if first(p, 'drill'):
            drills.append((gx, gy, f(first(p, 'drill')[1]) / 2, kind == 'thru_hole'))
        if kind == 'np_thru_hole' or 'F.Cu' not in ' '.join(first(p, 'layers')[1:]) and '*.Cu' not in first(p, 'layers'):
            continue
        if shape in ('rect', 'custom'):
            loc = stadium(w, h, 0, 2)
        elif shape == 'roundrect':
            loc = stadium(w, h, f(first(p, 'roundrect_rratio')[1]) * min(w, h))
        elif shape == 'oval':
            loc = stadium(w, h, min(w, h) / 2)
        else:
            loc = circle_pts(0, 0, w / 2)
        polys = [loc]
        if shape == 'custom' and first(p, 'primitives'):
            for g in find(first(p, 'primitives'), 'gr_poly'):
                polys.append(np.array([[f(q[1]), f(q[2])] for q in find(first(g, 'pts'), 'xy')]))
        for loc in polys:
            xy = np.array([rot(x, y, pa) for x, y in loc]) + [gx, gy]
            pads.append(xy)
for v in find(board, 'via'):
    x, y = f(first(v, 'at')[1]), f(first(v, 'at')[2])
    pads.append(circle_pts(x, y, f(first(v, 'size')[1]) / 2, 24))
    drills.append((x, y, f(first(v, 'drill')[1]) / 2, True))

# Check the rotation convention: track ends should sit on pad centres.
pad_centres = np.array([p.mean(axis=0) for p in pads])
ends = np.array([[f(s[1][1]), f(s[1][2])] for s in find(board, 'segment')] +
                [[f(s[2][1]), f(s[2][2])] for s in find(board, 'segment')])
hit = np.min(np.hypot(*(ends[:, None, :] - pad_centres[None]).transpose(2, 0, 1)), axis=1) < 0.05
print(f'track ends on a pad centre: {hit.sum()} of {len(ends)}')

# ---------------------------------------------------------------- meshes
meshes = []                                 # (mesh, colour, kwargs)
COL = dict(fr4=(0.72, 0.64, 0.42), mask=(0.05, 0.30, 0.17), cu_mask=(0.12, 0.42, 0.24),
           pad=(0.85, 0.72, 0.38), silk=(0.96, 0.96, 0.94), hole=(0.05, 0.05, 0.05))

# Board: FR4 core with holes (OCP), then the solder mask on top.
from OCP.gp import gp_Pnt, gp_Vec, gp_Ax2, gp_Dir
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeCylinder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

def shape_mesh(shape, lin=0.02, ang=0.3):
    BRepMesh_IncrementalMesh(shape, lin, False, ang, True)
    pts, tris, off = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face(ex.Current()); loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            nodes = [tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1)]
            pts += [(q.X(), q.Y(), q.Z()) for q in nodes]
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                tris.append((3, off + a - 1, off + (c if rev else b) - 1, off + (b if rev else c) - 1))
            off += len(nodes)
        ex.Next()
    return pv.PolyData(np.array(pts), np.array(tris).ravel()) if pts else None

mp = BRepBuilderAPI_MakePolygon()
for x, y in outline:
    mp.Add(gp_Pnt(x, -y, 0))
mp.Close()
core = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(mp.Wire()).Face(), gp_Vec(0, 0, T)).Shape()
for x, y, r, _ in drills:
    core = BRepAlgoAPI_Cut(core, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, -y, -1), gp_Dir(0, 0, 1)), r, T + 2).Shape()).Shape()
board_mesh = shape_mesh(core, 0.01, 0.2)
top = board_mesh.cell_centers().points[:, 2] > T - 1e-3
meshes.append((board_mesh.extract_cells(~top), COL['fr4'], {}))
meshes.append((board_mesh.extract_cells(top), COL['mask'], dict(specular=0.25)))

# Copper under the mask: tracks and filled zones, lighter green.
for s in find(board, 'segment'):
    if first(s, 'layer')[1] == 'F.Cu':
        m = prism(capsule(f(s[1][1]), f(s[1][2]), f(s[2][1]), f(s[2][2]), f(first(s, 'width')[1])), T, 0.012)
        meshes.append((m, COL['cu_mask'], dict(specular=0.3)))
for z in find(board, 'zone'):
    for fpz in find(z, 'filled_polygon'):
        if first(fpz, 'layer')[1] == 'F.Cu':
            pts = np.array([[f(q[1]), f(q[2])] for q in find(first(fpz, 'pts'), 'xy')])
            meshes.append((prism(pts, T, 0.006), COL['cu_mask'], dict(specular=0.3)))

# Exposed pads (gold), with the drill shown as a dark disc.
for xy in pads:
    meshes.append((prism(xy, T, 0.035), COL['pad'], dict(specular=0.6, specular_power=20)))
for x, y, r, plated in drills:
    if plated:
        meshes.append((prism(circle_pts(x, y, r, 24), T, 0.04), COL['hole'], {}))

# Silkscreen: lines, circles, polygons and text.
def silk_items(node, fx=0, fy=0, fa=0):
    for c in node:
        if not (isinstance(c, list) and c and first(c, 'layer') and first(c, 'layer')[1] == 'F.SilkS'):
            continue
        w = f(first(first(c, 'stroke'), 'width')[1]) if first(c, 'stroke') else 0.12
        g = lambda q: np.add(rot(f(q[1]), f(q[2]), fa), (fx, fy))
        if c[0] in ('fp_line', 'gr_line'):
            (x1, y1), (x2, y2) = g(first(c, 'start')), g(first(c, 'end'))
            yield prism(capsule(x1, y1, x2, y2, w), T, 0.045)
        elif c[0] in ('fp_circle', 'gr_circle'):
            cx, cy = g(first(c, 'center')); ex, ey = g(first(c, 'end')); r = np.hypot(ex - cx, ey - cy)
            ring = circle_pts(cx, cy, r, 40)
            for a, b in zip(ring, np.roll(ring, -1, axis=0)):
                yield prism(capsule(*a, *b, w), T, 0.045)
        elif c[0] in ('fp_poly', 'gr_poly'):
            yield prism(np.array([g(q) for q in find(first(c, 'pts'), 'xy')]), T, 0.045)

def text_mesh(s, x, y, size, ang, just):
    m = pv.Text3D(s, depth=0.04)
    b = m.bounds; m.points -= [b[0], (b[2] + b[3]) / 2, b[4]]
    scale = size / 1.0
    m.points[:, :2] *= scale * 0.95
    wtxt = m.bounds[1]
    m.points[:, 0] -= {'left': 0, 'right': wtxt}.get(just, wtxt / 2)
    m.rotate_z(ang, inplace=True)
    m.points += [x, -y, T + 0.01]
    return m

for item in silk_items(board):
    meshes.append((item, COL['silk'], {}))
for c in find(board, 'gr_text'):
    if first(c, 'layer')[1] != 'F.SilkS':
        continue
    at = first(c, 'at'); eff = first(c, 'effects')
    just = first(eff, 'justify')[1] if first(eff, 'justify') else 'center'
    meshes.append((text_mesh(c[1], f(at[1]), f(at[2]), f(first(first(eff, 'font'), 'size')[1]),
                             f(at[3]) if len(at) > 3 else 0, just), COL['silk'], {}))
for fp in find(board, 'footprint'):
    fx, fy = f(first(fp, 'at')[1]), f(first(fp, 'at')[2])
    fa = f(first(fp, 'at')[3]) if len(first(fp, 'at')) > 3 else 0.0
    for item in silk_items(fp, fx, fy, fa):
        meshes.append((item, COL['silk'], {}))
    for p in find(fp, 'property') + find(fp, 'fp_text'):
        if not first(p, 'layer') or first(p, 'layer')[1] != 'F.SilkS' or (first(p, 'hide') and first(p, 'hide')[1] == 'yes'):
            continue
        txt = p[2] if p[0] == 'property' else p[2]
        at = first(p, 'at'); gx, gy = np.add(rot(f(at[1]), f(at[2]), fa), (fx, fy))
        eff = first(p, 'effects'); size = f(first(first(eff, 'font'), 'size')[1])
        meshes.append((text_mesh(txt, gx, gy, size, f(at[3]) if len(at) > 3 else 0, 'center'), COL['silk'], {}))

# ---------------------------------------------------------------- STEP models (with colours)
_step_cache = {}
def load_step(path):
    if path in _step_cache:
        return _step_cache[path]
    doc = TDocStd_Document(TCollection_ExtendedString('doc'))
    rd = STEPCAFControl_Reader(); rd.SetColorMode(True); rd.ReadFile(path); rd.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    labels = []
    it = TDF_ChildIterator(st.BaseLabel(), False)
    while it.More():
        if st.IsFree_s(it.Value()):
            labels.append(it.Value())
        it.Next()
    parts = []
    def colour_of(shape):
        c = Quantity_Color()
        for t in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
            if ct.GetColor(shape, t, c):
                return (c.Red(), c.Green(), c.Blue())
        return None
    for lab in labels:
        shape = st.GetShape_s(lab)
        BRepMesh_IncrementalMesh(shape, 0.01, False, 0.2, True)
        ex = TopExp_Explorer(shape, TopAbs_SOLID); solids = []
        while ex.More():
            solids.append(ex.Current()); ex.Next()
        for sol in solids or [shape]:
            sc = colour_of(sol)
            fx_ = TopExp_Explorer(sol, TopAbs_FACE)
            groups = {}
            while fx_.More():
                face = fx_.Current(); col = colour_of(face) or sc or (0.6, 0.6, 0.6)
                groups.setdefault(col, []).append(face); fx_.Next()
            for col, faces in groups.items():
                from OCP.TopoDS import TopoDS_Compound
                from OCP.BRep import BRep_Builder
                comp = TopoDS_Compound(); bb = BRep_Builder(); bb.MakeCompound(comp)
                for fc in faces:
                    bb.Add(comp, fc)
                m = shape_mesh(comp)
                if m is not None:
                    parts.append((m, col))
    _step_cache[path] = parts
    return parts

def find_model(path):
    name = os.path.basename(path)
    for d in model_dirs:
        hits = glob.glob(os.path.join(d, '**', name), recursive=True)
        if hits:
            return hits[0]
    return None

def Rmat(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return {'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]

for fp in find(board, 'footprint'):
    fx, fy = f(first(fp, 'at')[1]), f(first(fp, 'at')[2])
    fa = f(first(fp, 'at')[3]) if len(first(fp, 'at')) > 3 else 0.0
    for mdl in find(fp, 'model'):
        path = find_model(mdl[1])
        if path is None:
            print('missing model', mdl[1]); continue
        off = [f(v) for v in first(first(mdl, 'offset'), 'xyz')[1:]]
        sca = [f(v) for v in first(first(mdl, 'scale'), 'xyz')[1:]]
        rx, ry, rz = [f(v) for v in first(first(mdl, 'rotate'), 'xyz')[1:]]
        # KiCad: p' = T(offset) Rz(-rz) Ry(-ry) Rx(-rx) S p, then the footprint rotation and position.
        M = Rmat('z', fa) @ Rmat('z', -rz) @ Rmat('y', -ry) @ Rmat('x', -rx) @ np.diag(sca)
        for m, col in load_step(path):
            mm = m.copy()
            mm.points = (Rmat('z', -rz) @ Rmat('y', -ry) @ Rmat('x', -rx) @ np.diag(sca) @ mm.points.T).T + off
            mm.points = (Rmat('z', fa) @ mm.points.T).T + [fx, -fy, T]
            meshes.append((mm, col, dict(specular=0.4, specular_power=15, smooth_shading=False)))

# ---------------------------------------------------------------- render
def render(name, cam, size=(2400, 1500), zoom=1.0):
    pl = pv.Plotter(off_screen=True, window_size=size, lighting='light_kit')
    pl.set_background('white')
    for m, col, kw in meshes:
        if m is not None and m.n_points:
            pl.add_mesh(m, color=col, **kw)
    pl.enable_anti_aliasing('ssaa')
    pl.camera_position = cam
    pl.camera.zoom(zoom)
    pl.screenshot(name, transparent_background=False)
    pl.close()

cx, cy = outline[:, 0].mean(), -outline[:, 1].mean()
render(out + '_iso.png', [(cx + 28, cy - 75, 80), (cx + 2, cy, 0), (0, 0, 1)], zoom=1.35)
render(out + '_top.png', [(cx, cy, 120), (cx, cy, 0), (0, 1, 0)], size=(2400, 1400), zoom=1.55)
print('done')
