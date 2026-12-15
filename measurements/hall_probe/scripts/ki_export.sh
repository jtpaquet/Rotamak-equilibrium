#!/bin/bash
# usage: ki_export.sh <file.kicad_sch> <out_basename>  -> pdf (cropped), png, xml netlist
set -e
sch=$1; out=$2
kicad-cli sch export pdf -e -n -b -o "$out.full.pdf" "$sch" >/dev/null
kicad-cli sch export netlist --format kicadxml -o "$out.xml" "$sch" >/dev/null
python3 - "$out" <<'PY'
import sys, subprocess
from PIL import Image, ImageOps
from pypdf import PdfReader, PdfWriter
out = sys.argv[1]
subprocess.run(['pdftoppm', '-r', '72', '-png', '-singlefile', out + '.full.pdf', out + '.tmp'], check=True)
im = Image.open(out + '.tmp.png').convert('L'); x0, y0, x1, y1 = ImageOps.invert(im).getbbox()
r = PdfReader(out + '.full.pdf'); pg = r.pages[0]; H = float(pg.mediabox.height); m = 4
pg.mediabox.lower_left = (x0 - m, H - y1 - m); pg.mediabox.upper_right = (x1 + m, H - y0 + m)
pg.cropbox.lower_left = pg.mediabox.lower_left; pg.cropbox.upper_right = pg.mediabox.upper_right
w = PdfWriter(); w.add_page(pg); w.write(out + '.pdf')
subprocess.run(['pdftoppm', '-r', '200', '-png', '-singlefile', out + '.pdf', out], check=True)
import os; os.remove(out + '.tmp.png'); os.remove(out + '.full.pdf')
import xml.etree.ElementTree as ET
for n in ET.parse(out + '.xml').getroot().iter('net'):
    print(n.get('name'), [(x.get('ref'), x.get('pin')) for x in n.iter('node')])
PY
