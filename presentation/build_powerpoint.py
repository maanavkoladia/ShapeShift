"""Build the editable, UT-styled final talk from the saved experiment results."""

import csv
import re
from pathlib import Path
from statistics import geometric_mean

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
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
    bar_rows(slide, [
        ("M = 128", [(fixed_wave[128], STONE)], str(fixed_wave[128])),
        ("M = 129", [(fixed_wave[129], ORANGE)], str(fixed_wave[129])),
    ], 1000, [0, 250, 500, 750, 1000], "Simulated completion cycles", y=2.63, spacing=1.03)
    label(slide, .82, 5.65, 11.5, .55, "The extra row triggers a second weight preload and drain.", 23, INK, True)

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

    slide = make_slide(deck, "Research methodology", "Matched PE and buffer budgets  |  Fixed, always split, and scheduled policies")
    topic(slide, .84, 2.33, 5.56, "64-PE RTL simulation",
          "Sweep operand and result ports. Replay mixed, decode-like, prefill-like and alternating sequences.")
    topic(slide, 6.92, 2.33, 5.55, "128 × 128 software model",
          "Compare CNN and decoder GEMMs with matched memory policies and bandwidth.")
    rect(slide, .84, 4.28, 11.61, .015, STONE)
    topic(slide, .84, 4.63, 11.4, "Correctness checks",
          "Exact GEMM outputs, per-cycle MAC activity, stalls and mode changes. The software passed 41 tests. The RTL checker caught all 10 injected faults.")

    slide = make_slide(deck, "What we changed and what we held fixed",
                       "We evaluated the prototype and the larger software model separately.")
    columns = [
        (.87, 3.20, "Experiment"),
        (4.15, 4.05, "Changed"),
        (8.40, 4.09, "Held fixed"),
    ]
    for x, width, heading in columns:
        label(slide, x, 2.27, width, .39, heading, 19, ORANGE, True)
    matrix = [
        ("RTL port sweep\nand sequence replay", "Partition, multicast,\ninput and result rates", "Same GEMMs, 64 PEs,\noperand capacity"),
        ("Larger GEMM model", "Array mode, memory policy,\nbacking and on-chip rates", "Same workload and total\nPE and buffer budgets"),
        ("Host planning", "Heuristic, neural prediction,\ncompiled schedule reuse", "Same decode GEMMs and\nassumed execution clock"),
    ]
    for y, row in zip((2.94, 3.98, 5.02), matrix, strict=True):
        rect(slide, .85, y - .16, 11.67, .012, STONE)
        for (x, width, _), text in zip(columns, row, strict=True):
            label(slide, x, y, width, .82, text, 17)
    label(slide, .86, 6.35, 11.66, .30, "Compare policies within each row; keep simulated cycles and measured CPU time distinct.", 15, GRAY)

    slide = make_slide(deck, "What multicast changes", "Both split cores need the same weight tile in this example.")
    for i, (heading, arrows, caption) in enumerate([
        ("Unicast", ("→", "→"), "Two source writes"),
        ("Multicast", ("↗", "↘"), "One source write, two bank deliveries"),
    ]):
        x = .90 + i * 5.98
        label(slide, x, 2.27, 5.4, .42, heading, 22, ORANGE, True)
        for j in range(2):
            y = 3.16 + j * 1.07
            rect(slide, x + 3.05, y, 1.83, .69, PALE)
            label(slide, x + 3.18, y + .17, 1.55, .34, f"Bank {j + 1}", 18, INK, True)
            label(slide, x + 1.88, (y if i == 0 else 3.46 + j * .43) + .13, .86, .42,
                  arrows[j], 29, ORANGE, True, PP_ALIGN.CENTER)
            if i == 0:
                rect(slide, x, y, 1.58, .69, STONE)
                label(slide, x + .12, y + .17, 1.34, .36, "Weight tile", 16, INK, True)
        if i == 1:
            rect(slide, x, 3.70, 1.58, .69, STONE)
            label(slide, x + .12, 3.87, 1.34, .36, "Weight tile", 16, INK, True)
        label(slide, x, 5.73, 5.47, .59, caption, 20, INK, True)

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

    slide = make_slide(deck, "What we learned")
    topic(slide, .85, 2.05, 11.55, "Use the split that fits the workload",
          "A faster kernel helps only if operand loading and result traffic leave a net gain.")
    topic(slide, .85, 3.55, 11.55, "Compile known shapes ahead of time",
          "A cached schedule keeps most of the gain on the request path.")
    topic(slide, .85, 5.05, 11.55, "Measure the hardware cost next",
          "Matched synthesis and place-and-route would establish frequency and area.")

    script = (HERE / "script.md").read_text(encoding="utf-8-sig").split("## Likely Q&A")[0]
    blocks = re.split(r"(?m)^## Slide (\d+): ", script)
    narration = list(zip(blocks[1::2], blocks[2::2], strict=True))
    if [int(number) for number, _ in narration] != list(range(1, len(deck.slides) + 1)):
        raise ValueError("Rehearsal script must contain one numbered block per slide")
    for slide, (_, block) in zip(deck.slides, narration, strict=True):
        _, speaker, spoken_text = block.split("\n", 2)
        slide.notes_slide.notes_text_frame.text = speaker.strip("*") + "\n\n" + spoken_text.strip()
    deck.save(HERE / "ShapeShift_UT_16_Architecture.pptx")


if __name__ == "__main__":
    build()
