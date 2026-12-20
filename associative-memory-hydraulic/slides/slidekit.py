"""Slide helpers shared by the timed talk: palette, text boxes with an overflow estimate, pictures that must stay inside the slide, notes, callouts. Problems are collected in `problems`."""
import math
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
NAVY, GREY, ORANGE, BLUE = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0xD5, 0x5E, 0x00), RGBColor(0x00, 0x72, 0xB2)
W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
problems = []


def est_height(paras, width_in, size):
    cpl = max(1, (width_in * 72 - 14.4) / (0.5 * size))
    lines = sum(max(1, math.ceil(len(p) / cpl)) for p in paras)
    return (lines * size * 1.22 + len(paras) * 6) / 72 + 0.15


def text(slide, items, left, top, width, height, size=18, color=GREY, bold=False, bullet=True, align=None, name="box"):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    paras = [items] if isinstance(items, str) else list(items)
    shown = [("• " + p if bullet and len(paras) > 1 else p) for p in paras]
    for i, p in enumerate(shown):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = para.add_run()
        r.text = p
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, "Calibri"
        r.font.color.rgb = color
        para.space_after = Pt(6)
        if align:
            para.alignment = align
    need = est_height(shown, width, size)
    if need > height + 0.05:
        problems.append(f"{name}: needs about {need:.2f} in but the box is {height:.2f} in")
    return tb


def title(slide, t, sub=None):
    text(slide, t, 0.55, 0.3, 12.2, 0.8, size=30, color=NAVY, bold=True, bullet=False, name="title: " + t[:30])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.08), Inches(1.4), Inches(0.06))
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()
    if sub:
        text(slide, sub, 0.55, 1.18, 12.2, 0.45, size=14, color=GREY, bullet=False, name="sub")


def picture(slide, name, left, top, max_w, max_h):
    w, h = Image.open(FIG / name).size
    s = min(max_w / w, max_h / h)
    pw, ph = w * s, h * s
    x, y = left + (max_w - pw) / 2, top + (max_h - ph) / 2
    if x < 0 or y < 0 or x + pw > W + 1e-6 or y + ph > H + 1e-6:
        problems.append(f"picture {name} leaves the slide")
    slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), Inches(pw), Inches(ph))


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def slide(t, sub=None):
    s = prs.slides.add_slide(BLANK)
    title(s, t, sub)
    return s


def callout(s, t, left, top, width, height, size=16, fill=RGBColor(0xFD, 0xF1, 0xE6), color=ORANGE):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.color.rgb = color
    tf = b.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = t; r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, "Calibri"
    p.alignment = PP_ALIGN.CENTER
    if est_height([t], width, size) > height + 0.05:
        problems.append(f"callout '{t[:25]}' overflows")



def card(slide, title_text, lines, left, top, width, height, size=14, fill=RGBColor(0xF3, 0xF7, 0xFB), edge=BLUE, name="card"):
    """A rounded card: a bold title and left-aligned lines. Overflow is estimated like every other text box."""
    from pptx.enum.text import MSO_ANCHOR
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.adjustments[0] = 0.04
    shp.fill.solid(); shp.fill.fore_color.rgb = fill; shp.line.color.rgb = edge
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title_text
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(size + 4), True, "Calibri", NAVY
    p.alignment = PP_ALIGN.LEFT
    p.space_after = Pt(4)
    for ln in lines:
        q = tf.add_paragraph()
        rr = q.add_run(); rr.text = ln
        rr.font.size, rr.font.name, rr.font.color.rgb = Pt(size), "Calibri", RGBColor(0x2B, 0x2B, 0x2B)
        q.alignment = PP_ALIGN.LEFT
        q.space_after = Pt(5)
    need = est_height([title_text] + list(lines), width - 0.1, size) + 0.15
    if need > height + 0.05:
        problems.append(f"{name}: needs about {need:.2f} in but the card is {height:.2f} in")
    return shp
