"""Build the editable, UT-styled final talk from the saved experiment results."""

import csv
import re
from pathlib import Path
from statistics import geometric_mean

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORANGE = "BF5700"
INK = "333F48"
GRAY = "53616A"
STONE = "D6D2C4"
PALE = "F4F2EE"
WHITE = "FFFFFF"
FONT = "Arial"


def rows(path):
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def rect(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color)
    shape.line.fill.background()
    return shape


def label(slide, x, y, w, h, value, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = True
    for index, line in enumerate(value.splitlines()):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = align
        paragraph.space_after = Pt(4)
        paragraph.font.name = FONT
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = RGBColor.from_string(color)
    return box


def topic(slide, x, y, w, heading, body):
    label(slide, x, y, w, .34, heading, 20, ORANGE, True)
    label(slide, x, y + .42, w, 1.0, body, 18)


def diagram_box(slide, x, y, w, h, title, detail=None, fill=PALE):
    rect(slide, x, y, w, h, fill)
    title_color = WHITE if fill == ORANGE else INK
    label(slide, x + .08, y + .13, w - .16, .29, title, 15, title_color, True, PP_ALIGN.CENTER)
    if detail:
        label(slide, x + .09, y + .48, w - .18, h - .51, detail, 12, GRAY, align=PP_ALIGN.CENTER)


def arrow(slide, x, y, w, h, downward=False, color=ORANGE):
    kind = MSO_SHAPE.DOWN_ARROW if downward else MSO_SHAPE.RIGHT_ARROW
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color)
    shape.line.fill.background()


def make_slide(deck, title, subtitle=None):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(WHITE)
    rect(slide, .72, .53, .56, .075, ORANGE)
    label(slide, .72, .77, 11.90, .72, title, 32, INK, True)
    if subtitle:
        label(slide, .74, 1.58, 11.82, .46, subtitle, 16, GRAY)
    rect(slide, .72, 6.98, 11.9, .012, STONE)
    label(slide, .72, 7.08, 8, .24, "SHAPESHIFT  /  ECE 382N", 10, GRAY)
    label(slide, 11.9, 7.08, .72, .24, str(len(deck.slides)), 10, GRAY, align=PP_ALIGN.RIGHT)
    return slide


def title_slide(deck):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(ORANGE)
    rect(slide, .88, 1.36, .88, .075, WHITE)
    label(slide, .88, 1.65, 11.55, 1.0, "ShapeShift", 59, WHITE, True)
    label(slide, .90, 3.01, 11, .95, "Scheduling matrix multiplication\non a partitionable systolic array", 28, WHITE)
    label(slide, .90, 5.72, 11.55, .42, "Ibraheem Moin  ·  Maanav Koladia  ·  Mazen Hassouna", 18, WHITE)
    label(slide, .90, 6.32, 11, .32, "The University of Texas at Austin  |  ECE 382N  |  Group 17", 14, WHITE)


def bar_rows(slide, entries, maximum, ticks, unit, y=2.45, spacing=.86, x=4.1, width=7.1):
    scale = width / maximum
    bottom = y + (len(entries) - 1) * spacing + .62
    for tick in ticks:
        tick_x = x + tick * scale
        rect(slide, tick_x, y - .18, .012, bottom - y + .18, STONE)
        label(slide, tick_x - .31, bottom + .09, .62, .28, str(tick), 12, GRAY, align=PP_ALIGN.CENTER)
    for index, (name, parts, total_text) in enumerate(entries):
        top = y + index * spacing
        label(slide, .76, top + .07, x - .99, .42, name, 18)
        left = x
        for value, color in parts:
            if value:
                rect(slide, left, top, value * scale, .43, color)
                left += value * scale
        label(slide, left + .14, top + .03, 1.08, .4, total_text, 18, INK, True)
    label(slide, x, bottom + .40, width, .33, unit, 14, GRAY, align=PP_ALIGN.CENTER)


def legend(slide, entries, y=2.03):
    x = 4.1
    for name, color, width in entries:
        rect(slide, x, y + .04, .17, .17, color)
        label(slide, x + .24, y, width, .29, name, 13, GRAY)
        x += width + .35


# ---------------------------------------------------------------------------
# Microarchitecture diagram helpers
# ---------------------------------------------------------------------------
STEEL = "9CADB7"


def node(slide, x, y, w, h, text, fill=PALE, size=14, color=INK, bold=True,
         kind=MSO_SHAPE.RECTANGLE, outline=None):
    """A filled shape with centred text inside it."""
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill)
    if outline:
        shape.line.color.rgb = RGBColor.from_string(outline)
        shape.line.width = Pt(1.25)
    else:
        shape.line.fill.background()
    frame = shape.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Inches(.03)
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for index, line in enumerate(text.splitlines()):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.alignment = PP_ALIGN.CENTER
        paragraph.font.name = FONT
        paragraph.font.size = Pt(size if index == 0 else size - 2)
        paragraph.font.bold = bold if index == 0 else False
        paragraph.font.color.rgb = RGBColor.from_string(color)
    return shape


def wire(slide, points, color=INK, width=1.75, head=True, dash=False):
    """A polyline of straight connectors; the last segment gets an arrowhead."""
    segments = list(zip(points, points[1:]))
    for index, ((x1, y1), (x2, y2)) in enumerate(segments):
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        line.line.color.rgb = RGBColor.from_string(color)
        line.line.width = Pt(width)
        ln = line.line._get_or_add_ln()
        if dash:
            ln.append(ln.makeelement(qn("a:prstDash"), {"val": "dash"}))
        if head and index == len(segments) - 1:
            ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def dot(slide, x, y, color=INK):
    node(slide, x - .05, y - .05, .1, .1, "", fill=color, kind=MSO_SHAPE.OVAL)


def frame_box(slide, x, y, w, h, color=STONE):
    """An unfilled outline used to group parts of a diagram."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.background()
    shape.line.color.rgb = RGBColor.from_string(color)
    shape.line.width = Pt(1.5)
    return shape


def wave_timeline(slide):
    """Per-wave preload/execute timelines for M = 128 and 129 (K = N = 128), from the study CSV."""
    R = 128
    data = {int(r["M"]): r for r in rows("results_study128/csv/gemm_128x128_w128.csv")
            if r["K"] == r["N"] == "128" and r["M"] in {"128", "129"}}
    x0, scale = 2.55, 9.0 / 1000
    for tick in (0, 250, 500, 750, 1000):
        rect(slide, x0 + tick * scale, 2.25, .012, 2.62, STONE)
        label(slide, x0 + tick * scale - .31, 4.95, .62, .28, str(tick), 12, GRAY, align=PP_ALIGN.CENTER)
    label(slide, x0, 5.27, 9.0, .3, "Simulated cycles  (fixed 128 × 128, K = N = 128, 128-row waves)", 13, GRAY,
          align=PP_ALIGN.CENTER)
    for index, m in enumerate((128, 129)):
        row = data[m]
        waves = [min(128, m - start) for start in range(0, m, 128)]
        execs = [w + R + 128 - 2 for w in waves]  # m + R + n - 2 per wave (docs/architecture.md)
        assert len(waves) == int(row["waves"]) and sum(execs) == int(row["execution_cycles"])
        assert R * len(waves) == int(row["preload_cycles"]) and R * len(waves) + sum(execs) == int(row["cycles"])
        y = 2.45 + index * 1.25
        label(slide, .8, y + .1, 1.6, .4, f"M = {m}", 20, INK, True)
        left = x0
        for wave, (w, e) in enumerate(zip(waves, execs)):
            node(slide, left, y, R * scale, .62, "preload", fill=STONE, size=12, bold=False)
            left += R * scale
            node(slide, left, y, e * scale, .62, f"wave {wave + 1}: {w} row{'s' if w > 1 else ''}",
                 fill=ORANGE, size=13, color=WHITE)
            left += e * scale
        label(slide, left + .12, y + .13, 1.1, .4, row["cycles"], 20, INK, True)
    label(slide, .82, 5.78, 11.6, .5,
          "The 129th row needs a second wave: another 128-clock weight preload plus fill and drain.", 20, INK, True)


def pe_slide(deck):
    slide = make_slide(deck, "Inside one processing element",
                       "Weight-stationary PE from rtl/src/ss_pe.sv  |  every register advances on one shared step enable")
    frame_box(slide, 1.15, 2.2, 7.15, 4.45)
    label(slide, 1.27, 6.28, 2.5, .3, "PE (r, c)", 13, GRAY, True)
    # weight register and LOAD chain
    label(slide, 2.25, 2.03, 1.9, .3, "w_in  (LOAD)", 13, GRAY)
    wire(slide, [(3.2, 2.0), (3.2, 2.55)])
    node(slide, 2.6, 2.55, 1.2, .5, "w_q\n8-bit weight", fill=STONE, size=13)
    wire(slide, [(2.6, 2.8), (1.55, 2.8), (1.55, 6.45), (1.55, 6.9)], color=GRAY, dash=True)
    label(slide, .15, 6.45, 1.35, .5, "to PE below\n(LOAD only)", 11, GRAY, align=PP_ALIGN.RIGHT)
    wire(slide, [(3.2, 3.05), (3.2, 4.3)])
    # activation path
    label(slide, .2, 3.27, .9, .3, "a_in", 14, INK, True, PP_ALIGN.RIGHT)
    wire(slide, [(.95, 3.55), (2.35, 3.55), (6.7, 3.55)])
    dot(slide, 2.35, 3.55)
    wire(slide, [(2.35, 3.55), (2.35, 4.6), (2.9, 4.6)])
    node(slide, 6.7, 3.3, 1.25, .5, "a_q\n8-bit", fill=STONE, size=13)
    wire(slide, [(7.95, 3.55), (8.9, 3.55)])
    label(slide, 8.0, 3.12, .9, .3, "a east", 14, INK, True)
    # multiply and add
    node(slide, 2.9, 4.3, .6, .6, "×", fill=ORANGE, size=22, color=WHITE, kind=MSO_SHAPE.OVAL)
    wire(slide, [(3.5, 4.6), (4.95, 4.6)])
    label(slide, 3.55, 4.68, 1.4, .3, "INT8 × INT8", 12, GRAY, align=PP_ALIGN.CENTER)
    node(slide, 4.95, 4.3, .6, .6, "+", fill=ORANGE, size=22, color=WHITE, kind=MSO_SHAPE.OVAL)
    # partial-sum path with the row < K bypass
    label(slide, 5.4, 2.03, .9, .3, "p_in", 14, INK, True)
    wire(slide, [(5.25, 2.0), (5.25, 2.75)], head=False)
    dot(slide, 5.25, 2.75)
    wire(slide, [(5.25, 2.75), (5.25, 4.3)])
    wire(slide, [(5.25, 2.75), (6.25, 2.75), (6.25, 5.38)])
    label(slide, 6.32, 4.2, 1.6, .5, "bypass:\nrow ≥ K", 12, GRAY)
    wire(slide, [(5.25, 4.9), (5.25, 5.38)])
    node(slide, 4.95, 5.38, 1.6, .42, "mux: row < K ?", fill=INK, size=12, color=WHITE, kind=MSO_SHAPE.ROUNDED_RECTANGLE)
    wire(slide, [(5.75, 5.8), (5.75, 5.95)])
    node(slide, 5.05, 5.95, 1.4, .5, "p_q\n32-bit sum", fill=STONE, size=13)
    wire(slide, [(5.75, 6.45), (5.75, 6.9)])
    label(slide, 5.9, 6.6, 1.2, .3, "p south", 14, INK, True)
    # right-hand notes
    for i, (head, body) in enumerate([
        ("Held weight", "LOAD shifts B down the column for R clocks, then w_q stays put for the whole wave."),
        ("One MAC per step", "p_out = p_in + a_in × w_q, signed INT8 inputs into an INT32 sum."),
        ("Padded rows forward", "Rows at or beyond K pass p_in through unchanged."),
        ("Lock-step", "A stall drops the shared step, freezing every PE together."),
    ]):
        label(slide, 9.2, 2.15 + i * 1.18, 3.5, .3, head, 16, ORANGE, True)
        label(slide, 9.2, 2.47 + i * 1.18, 3.5, .75, body, 13, INK)
    return slide


def boundary_slide(deck):
    slide = make_slide(deck, "How a split works: boundary muxes",
                       "rtl/src/ss_fabric.sv  |  only the boundary inputs change with the mode")
    cell, gap, cut = .27, .04, .62
    block = 4 * (cell + gap)
    gx, gy = 1.75, 2.75

    def origin(br, bc):
        return gx + bc * (block + cut), gy + br * (block + cut)

    for br in range(2):
        for bc in range(2):
            ox, oy = origin(br, bc)
            for r in range(4):
                for c in range(4):
                    rect(slide, ox + c * (cell + gap), oy + r * (cell + gap), cell, cell, ORANGE if (br + bc) % 2 == 0 else "D9772B")
    # edge banks
    node(slide, .55, gy, .95, 2 * block + cut, "A bank 0\nleft edge", fill=PALE, size=12)
    wire(slide, [(1.5, gy + block / 2), (gx, gy + block / 2)])
    wire(slide, [(1.5, gy + block + cut + block / 2), (gx, gy + block + cut + block / 2)])
    node(slide, gx, 2.1, 2 * block + cut, .42, "W bank 0 (top edge)", fill=PALE, size=12)
    for bc in range(2):
        cx = origin(0, bc)[0] + block / 2
        wire(slide, [(cx, 2.52), (cx, gy)], width=1.25)
    # column cut: activation muxes choose the left block's output or the split-edge A bank
    mx = gx + block + (cut - .42) / 2
    ix, iy = gx + block + cut / 2, gy + block + cut / 2
    node(slide, ix - .3, iy - .16, .6, .32, "A bank 1", fill=PALE, size=9, outline=STONE)
    for br in range(2):
        cy = origin(br, 0)[1] + block / 2
        node(slide, mx, cy - .2, .42, .4, "mux", fill=INK, size=10, color=WHITE)
        wire(slide, [(gx + block, cy), (mx, cy)], width=1.25)
        wire(slide, [(mx + .42, cy), (gx + block + cut, cy)], width=1.25)
    wire(slide, [(ix, iy - .16), (ix, origin(0, 0)[1] + block / 2 + .2)], color=GRAY, width=1.25)
    wire(slide, [(ix, iy + .16), (ix, origin(1, 0)[1] + block / 2 - .2)], color=GRAY, width=1.25)
    # row cut: weight and partial-sum muxes choose the block above or the split-edge W bank / zero sums
    my = gy + block + (cut - .4) / 2
    node(slide, gx + 2 * block + cut + .15, my - .02, 1.05, .44, "W bank 1\n+ zero sums", fill=PALE, size=10)
    for bc in range(2):
        cx = origin(0, bc)[0] + block / 2
        node(slide, cx - .3, my, .6, .4, "mux", fill=INK, size=10, color=WHITE)
        wire(slide, [(cx, gy + block), (cx, my)], width=1.25)
        wire(slide, [(cx, my + .4), (cx, gy + block + cut)], width=1.25)
    wire(slide, [(gx + 2 * block + cut + .15, my + .2), (origin(0, 1)[0] + block / 2 + .3, my + .2)], color=GRAY, width=1.25)
    # results
    bottom = gy + 2 * block + cut

    # legend for the two cut signals
    label(slide, .55, bottom + .15, 5.4, .8, "Results leave row 7, plus row 3 in a row split.\ncol_split drives the A muxes; row_split drives W / psum.\nFixed baseline: both tied to 0, same source.", 12, GRAY)
    # controller FSM on the right
    label(slide, 6.25, 2.05, 6.2, .35, "Controller (one counter for every core)", 17, ORANGE, True)
    states = [("IDLE", 6.45), ("LOAD", 8.45), ("EXEC", 10.45)]
    for name, x in states:
        node(slide, x, 2.6, 1.25, .8, name, fill=INK if name != "IDLE" else STONE, size=16,
             color=WHITE if name != "IDLE" else INK, kind=MSO_SHAPE.OVAL)
    wire(slide, [(7.7, 3.0), (8.45, 3.0)])
    wire(slide, [(9.7, 3.0), (10.45, 3.0)])
    wire(slide, [(11.07, 3.4), (11.07, 3.75), (7.07, 3.75), (7.07, 3.4)])
    label(slide, 7.72, 2.62, .8, .3, "cmd", 11, GRAY)
    label(slide, 9.62, 2.45, .95, .5, "R clocks", 11, GRAY, align=PP_ALIGN.CENTER)
    label(slide, 7.6, 3.8, 3.3, .3, "all m·n outputs accepted", 11, GRAY, align=PP_ALIGN.CENTER)
    for i, (head, body) in enumerate([
        ("Mode switch", "Accepted only in IDLE, after the old job drains: 1 cycle when idle."),
        ("Step enable", "step = busy · ¬in_stall · (no output ∨ output accepted)"),
        ("Backpressure", "A pending result beat stays bit-stable until the sink takes it."),
    ]):
        label(slide, 6.3, 4.3 + i * .82, 1.9, .3, head, 15, ORANGE, True)
        label(slide, 8.2, 4.3 + i * .82, 4.3, .75, body, 13, INK)
    return slide


def multicast_path(slide):
    """Operand-storage write path, unicast vs multicast (rtl/src/ss_fabric.sv, rtl/README.md)."""
    ports = {r["variant"]: r for r in rows("rtl/study/results/port_sweep.csv")
             if r["shape"].startswith("fixture") and r["P"] == "2" and r["W"] == "8"}
    for i, (heading, transfers, key) in enumerate([
        ("Unicast", [("edge 0, mcast 0", [0]), ("edge 1, mcast 0", [1])], "four"),
        ("Multicast", [("mcast 1", [0, 1])], "four+mc"),
    ]):
        x = .85 + i * 6.15
        label(slide, x, 2.1, 5.5, .4, heading, 22, ORANGE, True)
        node(slide, x, 2.75, 1.5, 1.0, "Operand link\n2 words / cycle", fill=STONE, size=13)
        ys = [3.0] if len(transfers) == 1 else [2.65, 3.45]
        for (text, banks), y in zip(transfers, ys):
            node(slide, x + 1.85, y - .02 if len(transfers) == 1 else y, 1.55, .55, "write lane\n" + text, fill=PALE, size=12,
                 outline=STONE)
            wire(slide, [(x + 1.5, y + .27), (x + 1.85, y + .27)])
            for b in banks:
                by = 2.55 + b * 1.15
                wire(slide, [(x + 3.4, y + .27), (x + 3.62, y + .27), (x + 3.62, by + .32), (x + 3.85, by + .32)])
        for b, core in enumerate(("core 0 (left edge)", "core 1 (split edge)")):
            by = 2.55 + b * 1.15
            node(slide, x + 3.85, by, 1.55, .64, f"A bank {b}\n8 rows × 8 words", fill=INK, size=12, color=WHITE)
            label(slide, x + 3.85, by + .66, 1.6, .3, "→ " + core, 11, GRAY)
        r = ports[key]
        label(slide, x, 4.75, 5.5, .4, f"Four-way: {r['source_words']} source → {r['delivered_words']} delivered", 19, INK, True)
        label(slide, x, 5.2, 5.5, .4, f"{r['load']} load cycles  ·  GEMM (8, 4, 8), A + B words", 15, GRAY)
    rect(slide, 6.6, 2.15, .012, 3.5, STONE)
    label(slide, .85, 5.95, 11.6, .6,
          "Multicast costs one bit per write lane and a second bank write-enable. Both cores still receive every word.", 17, INK)


def verification_flow(slide):
    """Model-checked RTL flow (rtl/README.md, rtl/RESULTS.md)."""
    steps = [
        ("systolic/model.py", "frozen reference\n(SHA-256 pinned)", STONE, INK),
        ("gen_vectors.py", "stimulus + expected\nper-clock results", PALE, INK),
        ("Verilator: tb_ss.sv", "fixed 8 × 8 and\nconfigurable 64-PE", ORANGE, WHITE),
        ("check.py", "MAC map, outputs,\nstalls, final flags", PALE, INK),
        ("PASS / FAIL", "exact integer match", INK, WHITE),
    ]
    for i, (head, body, fill, color) in enumerate(steps):
        x = .8 + i * 2.48
        node(slide, x, 2.35, 2.0, 1.25, head + "\n" + body, fill=fill, size=14, color=color)
        if i < len(steps) - 1:
            arrow(slide, x + 2.06, 2.86, .36, .22)
    label(slide, .8, 3.8, 11.7, .35, "Random backpressure and input stalls  ·  mode switches with a job in flight  ·  multi-K tiles",
          14, GRAY, align=PP_ALIGN.CENTER)
    for i, (big, small) in enumerate([
        ("41 / 41", "software unit tests"),
        ("88 + 51", "RTL cases pass (config + fixed)"),
        ("10 / 10", "injected RTL bugs caught"),
    ]):
        x = .8 + i * 3.97
        label(slide, x, 4.45, 3.7, .7, big, 36, ORANGE, True, PP_ALIGN.CENTER)
        label(slide, x, 5.2, 3.7, .35, small, 15, INK, align=PP_ALIGN.CENTER)
    label(slide, .8, 5.85, 11.7, .6,
          "Experiments: 64-PE RTL port sweep + replay  |  128 × 128 model, CNN + decoder GEMMs",
          15, INK, True, PP_ALIGN.CENTER)


def build():
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.3333), Inches(7.5)
    deck.core_properties.title = "ShapeShift"
    deck.core_properties.author = "Ibraheem Moin, Maanav Koladia, Mazen Hassouna"
    title_slide(deck)

    slide = make_slide(deck, "Prior work")
    topic(slide, .82, 2.03, 5.5, "Systolic accelerators",
          "TPU-style arrays reuse data as it moves between neighboring processing elements.")
    topic(slide, 6.91, 2.03, 5.5, "FlexSA",
          "Flexible subarrays improve the fit of irregular GEMMs in pruned CNN training.")
    rect(slide, .82, 4.26, 11.62, .015, STONE)
    label(slide, .82, 4.62, 11.5, 1.13,
          "Our question: when should an array change modes across a workload once data movement and planning are counted?",
          26, INK, True)

    slide = make_slide(deck, "Background: how a GEMM uses the array", "A (M × K) multiplied by B (K × N) produces C (M × N).")
    label(slide, 1.32, 2.15, 4.8, .38, "N output columns", 19, INK, True, PP_ALIGN.CENTER)
    for row in range(4):
        for column in range(5):
            rect(slide, 2.22 + column * .63, 2.77 + row * .61, .52, .5, ORANGE if row == 1 and column == 2 else PALE)
    label(slide, .81, 3.47, 1.22, .70, "K physical\nrows", 16, GRAY, align=PP_ALIGN.RIGHT)
    label(slide, 1.35, 5.43, 4.85, .45, "A moves right  →", 19, INK, True, PP_ALIGN.CENTER)
    label(slide, 1.35, 5.91, 4.85, .40, "Partial sums move down  ↓", 17, GRAY, align=PP_ALIGN.CENTER)
    topic(slide, 7.12, 2.43, 5.10, "Weight-stationary", "Each processing element holds a value from B.")
    topic(slide, 7.12, 4.26, 5.10, "M streams through time", "Preload, fill, and drain all contribute to completion time.")

    slide = make_slide(deck, "Where a fixed array loses time",
                       "Each diagram shows a different way a GEMM can underuse the same physical grid.")
    cases = [
        ("Narrow output", "Some columns never get work.", lambda r, c: c < 2),
        ("Shallow reduction", "Some rows forward sums without multiplying.", lambda r, c: r < 2),
        ("Tail tile", "A partial tile still needs another pass.", lambda r, c: r < 2 and c < 3),
    ]
    for i, (name, caption, active) in enumerate(cases):
        x = .86 + i * 4.02
        label(slide, x, 2.27, 3.62, .41, name, 20, INK, True, PP_ALIGN.CENTER)
        for row in range(4):
            for col in range(5):
                rect(slide, x + .57 + col * .51, 3.00 + row * .49, .44, .42,
                     ORANGE if active(row, col) else STONE)
        label(slide, x, 5.28, 3.62, .78, caption, 18, GRAY, align=PP_ALIGN.CENTER)
    legend(slide, [("Active PE", ORANGE, 1.13), ("Idle for this tile", STONE, 2.0)], y=6.25)

    fixed_wave = {
        int(row["M"]): int(row["cycles"])
        for row in rows("results_study128/csv/gemm_128x128_w128.csv")
        if row["N"] == row["K"] == "128" and row["M"] in {"128", "129"}
    }
    slide = make_slide(deck, "Motivation: one extra row costs another wave", "Fixed 128 × 128 software model  |  K = N = 128  |  128-row wave limit")
    wave_timeline(slide)

    slide = make_slide(deck, "Implementation: four modes, same PEs",
                       "64-PE RTL prototype  |  Four 4 × 4 blocks with configurable boundaries")
    diagram_box(slide, 4.51, 2.07, 4.22, .54, "Mode request + tile command", fill=ORANGE)
    arrow(slide, 6.49, 2.61, .26, .33, downward=True)
    diagram_box(slide, 4.51, 2.93, 4.22, .53, "Controller selects boundary muxes")
    arrow(slide, 6.49, 3.46, .26, .29, downward=True)
    diagram_box(slide, .83, 3.81, 2.77, 1.21, "Operand staging", "128 activation / 64 weight bytes\nMulticast writes when enabled")
    arrow(slide, 3.73, 4.19, .58, .21)
    rect(slide, 4.47, 3.76, 4.30, 1.52, STONE)
    for i in range(4):
        x, y = 4.57 + (i % 2) * 2.05, 3.84 + (i // 2) * .70
        diagram_box(slide, x, y, 1.98, .61, f"Block {i + 1} · 4 × 4")
    arrow(slide, 8.89, 4.19, .58, .21)
    diagram_box(slide, 9.64, 3.81, 2.83, 1.21, "Result port", "Ready / valid output beats\nINT32 partial sums")
    label(slide, 4.45, 5.42, 4.34, .38, "A moves right  ·  partial sums move down", 13, GRAY, align=PP_ALIGN.CENTER)
    for i, (mode, geometry, colors) in enumerate([
        ("Combined", "One 8 × 8", [ORANGE] * 4),
        ("Row split", "Two 4 × 8", [ORANGE, ORANGE, INK, INK]),
        ("Column split", "Two 8 × 4", [ORANGE, INK, ORANGE, INK]),
        ("Four-way", "Four 4 × 4", [ORANGE, INK, STONE, "9CADB7"]),
    ]):
        x = 1.12 + 3.02 * i
        for j, color in enumerate(colors):
            rect(slide, x + .25 * (j % 2), 6.11 + .25 * (j // 2), .22, .22, color)
        label(slide, x + .61, 6.09, 1.85, .28, mode, 16, ORANGE, True)
        label(slide, x + .61, 6.42, 1.85, .28, geometry, 14, GRAY)

    slide = make_slide(deck, "The scheduler chooses a mode for each GEMM",
                       "Host software chooses the plan; the RTL fabric executes the commands.")
    label(slide, .85, 2.22, 2.5, .28, "COMPILE A PLAN", 13, ORANGE, True)
    for i, (title, detail) in enumerate([
        ("Ordered GEMMs", "(M, K, N) for each layer"),
        ("Cost candidates", "Profiles, heuristic, or MLP"),
        ("Sequence optimizer", "Minimize cycles + switches"),
        ("Compiled plan", "Modes and logical tiles"),
    ]):
        x = .85 + i * 3.06
        diagram_box(slide, x, 2.71, 2.43, 1.03, title, detail)
        if i < 3:
            arrow(slide, x + 2.54, 3.08, .41, .17)
    rect(slide, 11.22, 3.74, .026, .50, ORANGE)
    rect(slide, 5.62, 4.23, 5.63, .026, ORANGE)
    arrow(slide, 5.52, 4.25, .22, .55, downward=True)
    label(slide, .85, 4.41, 2.5, .29, "REUSE & EXECUTE", 13, ORANGE, True)
    diagram_box(slide, .85, 4.91, 2.65, 1.05, "Known workload", "Shape signature + starting mode")
    arrow(slide, 3.62, 5.28, .56, .18)
    diagram_box(slide, 4.32, 4.91, 2.63, 1.05, "Cached plan", "Reuse the compiled sequence")
    arrow(slide, 7.07, 5.28, .60, .18)
    diagram_box(slide, 7.84, 4.91, 2.12, 1.05, "Command stream", "Mode changes + tiles")
    arrow(slide, 10.06, 5.28, .47, .18)
    diagram_box(slide, 10.64, 4.91, 2.02, 1.05, "RTL fabric", "Operand / result ports")

    slide = make_slide(deck, "Methodology: what we changed and held fixed",
                       "Compare fixed, always split, and scheduled modes under the same resource budgets.")
    columns = [
        (.87, 3.20, "Experiment"),
        (4.15, 4.05, "Changed"),
        (8.40, 4.09, "Held fixed"),
    ]
    for x, width, heading in columns:
        label(slide, x, 2.27, width, .39, heading, 19, ORANGE, True)
    matrix = [
        ("64-PE RTL simulations", "Mode and multicast\nSweep input and output rates", "Same GEMMs, PEs and storage\nCompare at each port setting"),
        ("128 × 128 GEMM model", "Array mode and memory policy\nSweep backing and on-chip rates", "Same layer shapes, PE count\nand aggregate buffers"),
        ("Host planning", "Heuristic, neural prediction,\nand cached schedule", "Same decode GEMMs\nSame assumed execution clock"),
    ]
    for y, row in zip((2.94, 3.98, 5.02), matrix, strict=True):
        rect(slide, .85, y - .16, 11.67, .012, STONE)
        for (x, width, _), text in zip(columns, row, strict=True):
            label(slide, x, y, width, .82, text, 17)
    label(slide, .86, 6.35, 11.66, .30, "RTL timing includes loads and stalls. Host planning is timed separately.", 15, GRAY)

    slide = make_slide(deck, "Methodology: every RTL run is model-checked",
                       "The Python reference and RTL simulator receive the same GEMM and mode.")
    verification_flow(slide)

    slide = make_slide(deck, "What multicast changes", "Split cores sharing an operand each need a copy. Shown: the two A banks.")
    multicast_path(slide)

    ports = {row["variant"]: row for row in rows("rtl/study/results/port_sweep.csv")
             if row["shape"].startswith("fixture") and row["P"] == "2" and row["W"] == "8"}
    slide = make_slide(deck, "Multicast made four-way splitting pay off", "RTL simulation  |  GEMM (8, 4, 8)  |  2 input / 8 output words per cycle")
    phase_colors = [("load", STONE), ("accept", INK), ("compute", ORANGE), ("out_stall", "9CADB7")]
    legend(slide, [("Operand load", STONE, 1.15), ("Accept", INK, .68),
                   ("Compute", ORANGE, .85), ("Output stalls", "9CADB7", 1.2)])
    bar_rows(slide, [
        (name, [(int(ports[key][phase]), color) for phase, color in phase_colors], ports[key]["total"])
        for key, name in [("fixed", "Fixed 8 × 8"), ("four", "Four-way, unicast"), ("four+mc", "Four-way, multicast")]
    ], 90, [0, 20, 40, 60, 80], "Cycles from first write to last accepted result")
    label(slide, .82, 6.05, 11.65, .5, "Multicast cut source writes from 128 words to 64.", 22, INK, True)

    replay = rows("rtl/study/results/replay.csv")
    fixed = {(r["seq"], r["P"], r["W"]): int(r["total"]) for r in replay if r["policy"] == "fixed"}
    slide = make_slide(deck, "Choosing when to split improved the replay", "RTL simulation  |  Geometric-mean speedup over fixed  |  12 settings per column")
    for x, name, width in [(1.00, "Policy", 5.5), (7.0, "Unicast", 1.75), (9.32, "Multicast", 2.25)]:
        label(slide, x, 2.44, width, .4, name, 18, ORANGE, True)
    for index, (key, name) in enumerate([
        ("always_four", "Always four-way"),
        ("python_selected", "Original Python scheduler"),
        ("rtl_oracle", "Scheduler using RTL profiles"),
    ]):
        y = 3.05 + index * .72
        rect(slide, .84, y - .12, 11.62, .012, STONE)
        label(slide, 1, y, 6.0, .42, name, 20, INK, index == 2)
        for multicast, x in [("False", 7.0), ("True", 9.32)]:
            speeds = [fixed[r["seq"], r["P"], r["W"]] / int(r["total"])
                      for r in replay if r["policy"] == key and r["mcast"] == multicast]
            label(slide, x, y, 2.0, .42, f"{geometric_mean(speeds):.3f}×", 20,
                  ORANGE if index == 2 else INK, index == 2)
    label(slide, .86, 5.78, 11.5, .46, "The RTL-profile scheduler beat fixed in all 12 multicast settings.", 21, INK, True)

    memory = rows("results_memory/layer_tuned_comparison.csv")
    slide = make_slide(deck, "Cycle savings held with matched memory", "128 × 128 software model  |  Four workloads  |  Three bandwidth settings")
    for index, (key, name) in enumerate([
        ("resnet50", "ResNet-50"), ("vgg16", "VGG-16"),
        ("decoder_prefill", "Decoder prefill"), ("decoder_decode", "Decoder decode"),
    ]):
        reductions = [100 * (1 - int(r["optimal_cycles"]) / int(r["fixed_cycles"]))
                      for r in memory if r["workload"] == key]
        y = 2.35 + index * .70
        rect(slide, .86, y + .51, 11.60, .012, STONE)
        label(slide, 1.0, y, 6.25, .44, name, 21)
        label(slide, 7.91, y, 4.35, .44, f"{min(reductions):.1f}–{max(reductions):.1f}% fewer cycles",
              21, ORANGE, True)
    label(slide, .86, 5.83, 11.5, .51, "Fixed and adaptive could each tune memory policy per GEMM.", 21, INK, True)

    predictor = {row["policy"]: row for row in rows("results_generalization/timings.csv")
                 if row["workload"] == "vgg16" and row["bandwidth"] == "128"}
    slide = make_slide(deck, "What the neural network actually predicts",
                       "A small host-side MLP estimates cycles for each candidate plan.")
    for i, (head, detail) in enumerate([
        ("Shape + plan", "Tile fit, traffic,\nand split geometry"),
        ("16 ReLU units", "Predict one\ncycle cost"),
        ("Scheduler", "Rank plans or\nprofile a shortlist"),
    ]):
        x = .87 + i * 4.12
        rect(slide, x, 2.30, 3.14, 1.57, PALE)
        label(slide, x + .18, 2.49, 2.78, .39, head, 20, ORANGE, True)
        label(slide, x + .18, 3.03, 2.78, .77, detail, 17)
        if i < 2:
            label(slide, x + 3.31, 2.82, .58, .46, "→", 26, ORANGE, True, PP_ALIGN.CENTER)
    exact, learned, heuristic = (predictor[key] for key in ("exact", "mlp_shortlist", "heuristic_shortlist"))
    label(slide, .87, 4.32, 11.53, .37, "VGG-16 shortlist experiment  |  128 I/O words per cycle", 17, GRAY, True)
    label(slide, .87, 4.93, 11.53, .47,
          f"{exact['profiles']} → {learned['profiles']} profiled plans   |   "
          f"{float(exact['seconds']):.1f} → {float(learned['seconds']):.1f} s on the host",
          24, INK, True)
    label(slide, .87, 5.76, 11.53, .61,
          f"The heuristic used the same profile count and took {float(heuristic['seconds']):.1f} s.",
          20, GRAY)

    plans = {row["policy"]: row for row in rows("results_next_steps/planning.csv")
             if row["workload"] == "decode" and row["clock_mhz"] == "1000" and row["uses"] == "1"}
    slide = make_slide(deck, "Planning overhead can erase a cycle win", "One illustrative decode step  |  Measured host time + modeled execution at assumed 1 GHz")
    legend(slide, [("GEMM execution", STONE, 1.48), ("Host planning", ORANGE, 1.30)])
    entries = []
    for key, name in [("fixed", "Fixed"), ("heuristic", "Cold heuristic"),
                      ("neural", "Cold neural planner"), ("exact_precompiled", "Cached exact")]:
        run = int(plans[key]["cycles"]) / 1e6
        total = float(plans[key]["total_ms"])
        entries.append((name, [(run, STONE), (max(0, total - run), ORANGE)], f"{total:.2f}"))
    bar_rows(slide, entries, 10, range(0, 11, 2), "Milliseconds per decode step", spacing=.69)
    label(slide, .83, 6.29, 11.70, .33, "Cached exact includes lookup; offline profiling is outside the request.", 15, GRAY)

    slide = make_slide(deck, "Conclusion", "Shape-aware scheduling saved cycles at the same PE budget.")
    reductions = [100 * (1 - int(r["optimal_cycles"]) / int(r["fixed_cycles"])) for r in memory]
    topic(slide, .85, 2.21, 11.55, f"{ports['fixed']['total']} → {ports['four+mc']['total']} cycles in RTL",
          "Four-way splitting paid off once multicast removed duplicate operand writes.")
    topic(slide, .85, 3.63, 11.55, f"{min(reductions):.1f}–{max(reductions):.1f}% fewer GEMM cycles in the software model",
          "Scheduled modes improved the tested CNN and decoder workloads under matched budgets.")
    topic(slide, .85, 5.05, 11.55, "Cached planning kept the decode savings",
          "Cold neural planning erased the savings on the tested one-shot decode.")

    for draw_backup in (pe_slide, boundary_slide):
        backup = draw_backup(deck)
        backup._element.set("show", "0")

    script = (HERE / "script.md").read_text(encoding="utf-8-sig")
    main_script, backup_script = script.split("## Backup slides", 1)
    script = main_script + backup_script[backup_script.index("## Slide "):]
    blocks = re.split(r"(?m)^## Slide (\d+): ", script)
    narration = list(zip(blocks[1::2], blocks[2::2], strict=True))
    if [int(number) for number, _ in narration] != list(range(1, len(deck.slides) + 1)):
        raise ValueError("Rehearsal script must contain one numbered block per slide")
    for slide, (_, block) in zip(deck.slides, narration, strict=True):
        _, speaker, spoken_text = block.split("\n", 2)
        slide.notes_slide.notes_text_frame.text = speaker.strip("*") + "\n\n" + spoken_text.strip()
    deck.save(HERE / "ShapeShift_UT_Final_Talk.pptx")


if __name__ == "__main__":
    build()
