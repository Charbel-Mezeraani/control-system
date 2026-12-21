"""Slide helpers for the NAVY main talk (slides/build_slides.py): palette, background, text boxes with real hanging-indent bullets and true sub/superscripts, cards, callouts, pictures that must
stay on the slide, speaker notes. Problems (estimated text overflow, a picture leaving the slide) are collected in `problems`.

Markup inside any text: _{x} is a subscript, ^{x} a superscript (real run baselines, not underscores). A paragraph is a str, or a list of segments, each a str or (str, {"color":, "bold":, "size":}),
or a dict {"text": <str or segments>, "size":, "color":, "bold":, "space":} for a line with its own style.
Colour roles match slides/navy_figures.py: cyan = recovery path / ACCEPT, amber = FLAG, simulated outage or evaluation only, slate = context.
"""
import math
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
rgb = lambda h: RGBColor.from_string(h.lstrip("#").upper())  # noqa: E731
BG, PANEL, PANEL_HI, DEEP = rgb("0B1D3A"), rgb("13305A"), rgb("17406F"), rgb("0F2547")
INK, MUTED, SLATE = rgb("EAF2FF"), rgb("9DB2CF"), rgb("6F86A8")
CYAN, AMBER = rgb("4CC9F0"), rgb("FFA62B")
W, H = 13.333, 7.5
FONT = "Calibri"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
problems = []
for _bg in (prs.slide_master,):
    _bg.background.fill.solid()
    _bg.background.fill.fore_color.rgb = BG


def est_height(paras, width_in, size):
    cpl = max(1, (width_in * 72 - 14.4) / (0.5 * size))
    lines = sum(max(1, math.ceil(len(p) / cpl)) for p in paras)
    return (lines * size * 1.22 + len(paras) * 6) / 72 + 0.15


_TOK = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\})")


def _plain(spec):
    segs = [spec] if isinstance(spec, (str, tuple)) else list(spec)
    out = ""
    for s in segs:
        out += s if isinstance(s, str) else s[0]
    return _TOK.sub(lambda m: m.group(0)[2:-1], out)


def _runs(par, spec, size, color, bold):
    segs = [spec] if isinstance(spec, (str, tuple)) else list(spec)
    for seg in segs:
        txt, st = (seg, {}) if isinstance(seg, str) else seg
        for piece in _TOK.split(txt):
            if not piece:
                continue
            sub, sup = piece.startswith("_{"), piece.startswith("^{")
            r = par.add_run()
            r.text = piece[2:-1] if (sub or sup) else piece
            r.font.size, r.font.name = Pt(st.get("size", size)), FONT
            r.font.bold = st.get("bold", bold)
            r.font.color.rgb = st.get("color", color)
            if sub or sup:
                r.font._element.set("baseline", "-25000" if sub else "30000")


def _bullet(par, indent_in=0.26):
    pPr = par._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent_in))))
    pPr.set("indent", str(-int(Inches(indent_in))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
    pPr.append(bu)


def _fill_frame(tf, paras, size, color, bold, bullet, align, space=6):
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        d = p if isinstance(p, dict) else {"text": p}
        _runs(par, d["text"], d.get("size", size), d.get("color", color), d.get("bold", bold))
        par.space_after = Pt(d.get("space", space))
        if align:
            par.alignment = align
        if bullet and len(paras) > 1 and not isinstance(p, dict):
            _bullet(par)
    return tf


def _need(paras, width_in, size):
    tot = 0.0
    for p in paras:
        d = p if isinstance(p, dict) else {"text": p}
        tot += est_height([_plain(d["text"])], width_in, d.get("size", size)) - 0.15 - 6 / 72 + d.get("space", 6) / 72
    return tot + 0.15


def text(slide, items, left, top, width, height, size=18, color=INK, bold=False, bullet=True, align=None, name="box"):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    paras = [items] if isinstance(items, (str, dict)) else list(items)
    _fill_frame(tf, paras, size, color, bold, bullet, align)
    need = _need(paras, width - (0.26 if bullet and len(paras) > 1 else 0), size)
    if need > height + 0.05:
        problems.append(f"{name}: needs about {need:.2f} in but the box is {height:.2f} in")
    return tb


def slide(t, sub=None, number=True):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    text(s, t, 0.55, 0.28, 11.7, 0.8, size=30, color=INK, bold=True, bullet=False, name="title: " + t[:30])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.06), Inches(1.4), Inches(0.06))
    bar.fill.solid(); bar.fill.fore_color.rgb = CYAN; bar.line.fill.background()
    if sub:
        text(s, sub, 0.55, 1.14, 12.2, 0.55, size=20, color=MUTED, bullet=False, name="sub: " + sub[:30])
    if number:
        n = len(prs.slides)
        text(s, str(n), 12.45, 0.1, 0.6, 0.5, size=13, color=SLATE, bullet=False, align=PP_ALIGN.RIGHT, name="slide number")
    return s


def bare_slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    return s


def picture(slide, name, left, top, max_w, max_h):
    w, h = Image.open(FIG / name).size
    sc = min(max_w / w, max_h / h)
    pw, ph = w * sc, h * sc
    x, y = left + (max_w - pw) / 2, top + (max_h - ph) / 2
    if x < 0 or y < 0 or x + pw > W + 1e-6 or y + ph > H + 1e-6:
        problems.append(f"picture {name} leaves the slide")
    slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), Inches(pw), Inches(ph))


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def _shape(slide, left, top, width, height, fill, edge, dashed=False, lw=1.5, radius=0.05):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.adjustments[0] = radius
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = edge
    shp.line.width = Pt(lw)
    if dashed:
        shp.line.dash_style = 4          # MSO_LINE.DASH
    shp.shadow.inherit = False
    return shp


def callout(slide, t, left, top, width, height, size=18, fill=PANEL_HI, edge=CYAN, color=INK, bold=True, name="callout"):
    b = _shape(slide, left, top, width, height, fill, edge, lw=1.8)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.2)
    paras = [t] if isinstance(t, (str, dict)) else list(t)
    _fill_frame(tf, paras, size, color, bold, False, PP_ALIGN.CENTER, space=3)
    need = _need(paras, width - 0.4, size)
    if need > height + 0.05:
        problems.append(f"{name} '{_plain(paras[0] if isinstance(paras[0], str) else paras[0]['text'])[:25]}': needs {need:.2f} in, has {height:.2f}")
    return b


def card(slide, title_text, lines, left, top, width, height, size=17, fill=PANEL, edge=CYAN, title_color=CYAN, dashed=False, name="card", bullet=False):
    """A rounded card: a bold coloured title and left-aligned lines (each a paragraph spec)."""
    shp = _shape(slide, left, top, width, height, fill, edge, dashed=dashed, lw=1.8)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.1)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    paras = [{"text": title_text, "size": size + 4, "bold": True, "color": title_color, "space": 5}] + list(lines)
    _fill_frame(tf, paras, size, INK, False, bullet, PP_ALIGN.LEFT, space=5)
    need = _need(paras, width - 0.36 - (0.26 if bullet else 0), size) + 0.1
    if need > height + 0.05:
        problems.append(f"{name}: needs about {need:.2f} in but the card is {height:.2f} in")
    return shp


# ------------------------------------------------------------------------------------------------ conceptual node-and-connection artwork (editable shapes, low visual weight)
def _alpha(shape_line, pct):
    """Give the solid colour of a line a transparency (pct = opacity in percent)."""
    clr = shape_line._get_or_add_ln().find(qn("a:solidFill")).find(qn("a:srgbClr"))
    for old in clr.findall(qn("a:alpha")):
        clr.remove(old)
    clr.append(clr.makeelement(qn("a:alpha"), {"val": str(int(pct * 1000))}))


def node_motif(slide, left, top, width, height, n_in=5, n_out=4, missing=None, node_d=0.17, name="Weighted-link motif"):
    """A single-layer weighted-connection motif: n_in input nodes on the left, n_out output nodes on the right, every input linked to every output by a thin cyan line (line weight and opacity vary,
    like link weights; no hidden layer). Input number `missing` (0-based) is the unavailable sensor: an amber ring with no links (a solid ring: a dashed outline breaks up at this size). Conceptual artwork, not a diagram of the 14 sensors.
    Returns the group shape (all parts stay editable shapes)."""
    from pptx.enum.shapes import MSO_CONNECTOR
    grp = slide.shapes.add_group_shape()
    grp.name = name
    r = node_d / 2
    xi, xo = left + r, left + width - r
    ys = lambda n: [top + r + k * (height - node_d) / (n - 1) for k in range(n)]  # noqa: E731
    yin, yout = ys(n_in), ys(n_out)
    for i, y0 in enumerate(yin):
        if i == missing:
            continue
        for j, y1 in enumerate(yout):
            c = grp.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(xi), Inches(y0), Inches(xo), Inches(y1))
            c.line.color.rgb = CYAN
            c.line.width = Pt(0.5 + 0.75 * ((i * 3 + j * 5) % 4) / 3)
            _alpha(c.line, 22 + 36 * ((i * 2 + j * 3) % 4) / 3)
            c.name = f"link {i + 1}-{j + 1}"
    for i, y in enumerate(yin):
        o = grp.shapes.add_shape(MSO_SHAPE.OVAL, Inches(xi - r), Inches(y - r), Inches(node_d), Inches(node_d))
        o.shadow.inherit = False
        o.fill.solid(); o.fill.fore_color.rgb = BG
        if i == missing:
            o.line.color.rgb = AMBER; o.line.width = Pt(2.0)
            o.name = "unavailable sensor (amber)"
        else:
            o.line.color.rgb = CYAN; o.line.width = Pt(1.25); _alpha(o.line, 85)
            o.name = f"input {i + 1}"
    for j, y in enumerate(yout):
        o = grp.shapes.add_shape(MSO_SHAPE.OVAL, Inches(xo - r), Inches(y - r), Inches(node_d), Inches(node_d))
        o.shadow.inherit = False
        o.fill.solid(); o.fill.fore_color.rgb = BG
        o.line.color.rgb = CYAN; o.line.width = Pt(1.25); _alpha(o.line, 85)
        o.name = f"output {j + 1}"
    return grp


# ------------------------------------------------------------------------------------------------ editable diagram parts (native shapes, not pictures)
def node(slide, t, left, top, width, height, size=22, fill=PANEL, edge=CYAN, color=INK, bold=False, dashed=False, lw=2.0, name="node", align=PP_ALIGN.CENTER):
    """A rounded box with centred text (a paragraph spec or a list of them): one editable shape, used for the simple diagrams on slides 4 and 6."""
    b = _shape(slide, left, top, width, height, fill, edge, dashed=dashed, lw=lw, radius=0.12)
    b.name = name
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.15)
    paras = [t] if isinstance(t, (str, dict)) else list(t)
    _fill_frame(tf, paras, size, color, bold, False, align, space=3)
    need = _need(paras, width - 0.3, size)
    if need > height + 0.05:
        problems.append(f"{name}: needs about {need:.2f} in but the box is {height:.2f} in")
    return b


def arrow(slide, x0, y0, x1, y1, color=CYAN, dashed=False, lw=3.0, head=True, name="arrow"):
    """A straight connector with an arrow head at (x1, y1) (inches)."""
    from pptx.enum.shapes import MSO_CONNECTOR
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    if dashed:
        c.line.dash_style = 4
    if head:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    c.name = name
    return c
