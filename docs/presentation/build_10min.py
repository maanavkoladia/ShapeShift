"""Create the simplified nine-slide, ten-minute presentation."""
import sys, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.presentation_tools'))
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement

P = Presentation()
P.slide_width, P.slide_height = Inches(13.333333), Inches(7.5)
BLACK, BLUE, TEAL = '000000', '2563EB', '0D9488'
NOTES = []

def text(s, value, x, y, w, h, size=26, bold=False, center=False):
    shape = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(value.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = 'Aptos'
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(BLACK)
        p.space_after = Pt(10)
        if center: p.alignment = PP_ALIGN.CENTER
    return shape

def rect(s, x, y, w, h, fill=BLUE):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    sh.line.fill.background()
    sh._element.spPr.append(OxmlElement('a:effectLst'))
    return sh

def grid(s, x, y, side=2.5, parts=1, activecols=8):
    for r in range(8):
        for c in range(8):
            gapx = .12 if parts == 4 and c >= 4 else 0
            gapy = .12 if parts in (2,4) and r >= 4 else 0
            step = (side-.12)/8
            col = BLUE if parts == 1 or r < 4 else TEAL
            sh = rect(s, x+c*step+gapx, y+r*step+gapy, step-.025, step-.025, col if c < activecols else 'FFFFFF')
            if c >= activecols:
                sh.line.color.rgb = RGBColor.from_string(BLACK)
                sh.line.width = Pt(.65)

def slide(title, seconds, note, source):
    s = P.slides.add_slide(P.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = RGBColor.from_string('FFFFFF')
    text(s, title, .7, .55, 12, 1.05, 34, True)
    text(s, f'{len(P.slides):02d}', 12.1, 7.0, .5, .25, 11)
    s.notes_slide.notes_text_frame.text = f'Target time: {seconds} seconds.\n\n{note}\n\nSources: {source}'
    NOTES.append((title, seconds, note, source))
    return s

def bottom(s, message):
    rect(s, .75, 6.15, .06, .5)
    text(s, message, .98, 6.19, 11.5, .65, 24, True)

with (ROOT/'results/study128/csv/gemm_128x128_w128.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
data = {(int(r['M']),int(r['K']),int(r['N'])):r for r in rows}

s = slide('ShapeShift: make one array fit more workloads', 45,
    'Our goal is to get more useful work from the same compute resources. We start with a 128 by 128 systolic array and investigate whether it should operate as one large array or as smaller cooperating or independent cores. A systolic array is a grid of processing elements that multiply and accumulate as data moves through it. Different matrix shapes may benefit from different operating modes. Today we are presenting the fixed-array measurements that guide that design. We have not yet measured a speedup from partitioning. The images are schematic: every proposed mode preserves 16,384 MAC processing elements.',
    'Original proposal, slides 5–8; docs/architecture.md')
grid(s, 2.0, 2.1, 2.6)
text(s, '→', 6.0, 2.8, 1, 1, 48, True, True)
grid(s, 8.5, 2.1, 2.6, 4)
text(s, 'One 128×128 array', 1.3, 4.95, 4, .5, 27, True, True)
text(s, 'Four 64×64 cores', 7.8, 4.95, 4, .5, 27, True, True)
text(s, 'ECE 382N • Group 17\nIbraheem Moin • Maanov Koladia • Mazen Hassouna', .9, 6.15, 11.7, .75, 18, center=True)

s = slide('One fixed shape leaves hardware idle', 60,
    'Matrix multiplication is the main computation we study. A fixed array cannot adapt its dimensions to every input. In this schematic, the left workload uses all columns, while the right workload uses only a few. The outlined cells still exist, but do no useful multiplication. There is also a time cost: loading weights and filling and draining the array take clocks even when the matrix fits spatially. Our utilization metric counts useful multiply-accumulates divided by all physical processing elements times total cycles. The picture illustrates spatial occupancy only; it is not a measured utilization percentage. This motivates adapting the effective array shape, but we first need to identify the actual sources of waste.',
    'docs/architecture.md; original proposal, slide 3')
grid(s, 2.0, 2.0, 2.8)
grid(s, 8.3, 2.0, 2.8, activecols=2)
text(s, 'Wide matrix', 1.4, 5.0, 4, .5, 28, True, True)
text(s, 'Narrow matrix', 7.7, 5.0, 4, .5, 28, True, True)
bottom(s, 'Unused processing elements still count toward the hardware budget.')

s = slide('We are in Phase 1: measure before we redesign', 60,
    'This follows the original proposal. Phase 1 characterizes the fixed baseline. We have built a cycle-by-cycle Python model and collected shape sweeps, traces and utilization results. The original study focused on a 64 by 64 array; the expanded study centers on 128 by 128. The current collection is complete for the defined experiments, and we are now interpreting the findings. Phase 2 is the shape-adaptive design and mapper. After that, we compare the modes fairly using the same workloads and resources. The diagram is a project roadmap, not a claim that the architecture is already implemented. The immediate purpose of Phase 1 is to tell us which cases deserve attention in Phase 2.',
    'Original proposal, slides 5–8; results/study128/analysis.md')
for x, number, title, subtitle in [(1.0,'1','Measure','Current work'),(5.0,'2','Partition','Next'),(9.0,'3','Compare','Then evaluate')]:
    text(s, number, x, 2.25, 3.3, 1.0, 64, True, True)
    text(s, title, x, 3.65, 3.3, .6, 30, True, True)
    text(s, subtitle, x, 4.55, 3.3, .5, 23, center=True)
rect(s, 1.2, 5.25, 2.9, .07)
bottom(s, 'Use measured failure cases to guide the design.')

s = slide('We tested thousands of matrix shapes', 75,
    'The 128 by 128 baseline contains 66,628 unique matrix shapes. That includes every M and N combination from 1 through 256 at K equal to 128, plus aligned, skinny, wide and irregular cases and illustrative neural-network layer dimensions. We also compare 107 common shapes across 18 configurations: different array sizes, aspect ratios and wave lengths. Each distinct wave is simulated clock by clock and its measured counters can be reused when the exact same independent wave repeats. Direct runs check that this composition is correct. The saved validation report passes. These workloads are a controlled experiment, not a traced production workload mix. We use them to isolate causes rather than claim an average real-world speedup.',
    'results/study128/analysis.md §1; validation/validation_report.json')
text(s, f'{len(rows):,}', 1.0, 2.0, 5.3, 1.1, 76, True, True)
text(s, 'matrix shapes', 1.0, 3.35, 5.3, .6, 30, center=True)
text(s, '18', 7.0, 2.0, 5.3, 1.1, 76, True, True)
text(s, 'configurations', 7.0, 3.35, 5.3, .6, 30, center=True)
text(s, 'Measure cycles • Identify idle capacity • Check correctness', 1.0, 4.9, 11.4, .7, 25, center=True)
bottom(s, 'The dataset explains where the fixed array loses useful work.')

s = slide('Even a perfect fit spends most capacity on overhead', 90,
    'Consider an aligned matrix multiplication with M, K and N all 128 on a 128 by 128 array. Every physical row and column participates, yet overall utilization is only 25.1 percent. The measured run takes 510 clocks. About 25.1 percent of its PE-cycle capacity is idle during weight loading, and 49.8 percent is idle during execution fill and drain. The remaining 25.1 percent is useful multiplication. The two bar segments show useful versus all non-useful capacity, not a sequence of wall-clock phases. This is a result of our serial-loading model and the 128-row wave limit, not a universal ceiling for real accelerators. It tells us that fixing spatial mismatch alone is insufficient: we must consider temporal overhead too.',
    'results/study128/csv/gemm_128x128_w128.csv: M=K=N=128; docs/architecture.md')
r = data[(128,128,128)]
u = float(r['mac_utilization'])*100
text(s, f'{u:.1f}%', .95, 1.85, 5.0, 1.35, 86, True)
text(s, 'useful capacity', 1.05, 3.3, 5, .6, 31)
text(s, '128×128 array\n128×128×128 GEMM', 7.3, 2.25, 5.0, 1.4, 28)
rect(s, 1.05, 4.6, 11.2*u/100, .62, BLUE)
rect(s, 1.05+11.2*u/100+.04, 4.6, 11.2*(1-u/100)-.04, .62, 'BBD4FF')
text(s, 'Useful work', 1.05, 5.37, 3.4, .4, 21, True)
text(s, 'Weight loading + pipeline fill / drain', 4.4, 5.37, 7.7, .4, 21)
bottom(s, 'A good spatial fit does not eliminate loading and pipeline costs.')

s = slide('One extra row can cause a sharp utilization drop', 75,
    'Here we change only M, the number of input rows streamed over time. K and N both stay at 128. With M equal to 128, all work fits into one M wave and the measured time is 510 cycles. Increasing M to 129 adds a second wave containing just one row. That second wave still pays loading and pipeline costs, increasing total time to 893 cycles. Utilization drops from 25.10 to 14.45 percent for less than one percent additional useful work. There are related effects at K and N tile boundaries, with different spatial mechanisms. We focus on this single example because it makes the problem visible. These tail cases are important tests for a future partitioning strategy; we have not yet shown that splitting fixes them.',
    'results/study128/csv/gemm_128x128_w128.csv: (128,128,128), (129,128,128)')
text(s, 'Same 128×128 array; K = N = 128', .9, 1.52, 11.5, .35, 19)
for x,m in [(1.1,128),(7.2,129)]:
    rr=data[(m,128,128)]
    text(s, f'M = {m}', x, 1.95, 5.0, .7, 32, True, True)
    text(s, f"{float(rr['mac_utilization'])*100:.1f}%", x, 3.0, 5.0, 1.2, 70, True, True)
    text(s, f"{int(rr['cycles']):,} cycles", x, 4.6, 5.0, .6, 29, center=True)
text(s, '→', 6.0, 3.2, .8, .9, 38, True, True)
bottom(s, 'The extra row starts a new wave and pays the overhead again.')

s = slide('Longer waves help—but need larger buffers', 75,
    'A wave is a group of input rows streamed through the array before the next reload. Longer waves amortize fixed overhead when M is large enough. For the illustrative projection with dimensions 2048 by 4096 by 4096, increasing the wave limit from 128 to 1024 reduces measured total cycles from 8.36 million to 2.88 million. However, the required A-input and output buffer capacities each grow by eight times, from 16,384 to 131,072 words. For M equal to 1 or 32 at the same K and N, longer waves do not help once the whole M dimension already fits. This is why we should not assume that simply adding buffering solves every low-utilization case. The comparison is a fixed-array result, not a reconfiguration result.',
    'results/study128/analysis.md §4; CSVs 128x128_w128 and 128x128_w1024')
text(s, 'Example: M = 2,048; K = N = 4,096', .9, 1.52, 11.5, .35, 19)
text(s, '8.36 M', 1.05, 2.1, 4.8, 1.1, 64, True, True)
text(s, '→', 6.0, 2.3, .8, .9, 38, True, True)
text(s, '2.88 M', 7.3, 2.1, 4.8, 1.1, 64, True, True)
text(s, 'cycles with a 128-row wave', 1.0, 3.55, 4.9, .8, 25, center=True)
text(s, 'cycles with a 1,024-row wave', 7.25, 3.55, 4.9, .8, 25, center=True)
text(s, 'Cost: 8× the capacity of each buffer', 1.0, 4.9, 11.3, .6, 30, True, True)
bottom(s, 'Small-M workloads need a different strategy: longer waves do not help.')

s = slide('Next: choose a mode that fits the workload', 75,
    'The proposed architecture has four 64 by 64 building blocks. They could operate together as a 128 by 128 array, as two medium arrays, or as four smaller cores. The two-way picture shows a row split into two 64 by 128 arrays; a column split into two 128 by 64 arrays is also a candidate. Phase 1 motivates trying smaller effective dimensions for short streams and poorly filled tiles, while retaining a combined mode. However, a single smaller array can have higher utilization and still take longer because it has fewer processing elements. Therefore the four cores must be evaluated concurrently at the whole-fabric level. Routing, operand delivery and any partial-sum reduction have costs. These operating modes are proposed, not implemented or measured.',
    'Original proposal, slide 6; results/study128/analysis.md §§5–6')
for x,parts,label in [(1.15,1,'Combined'),(5.2,2,'Two-way split'),(9.25,4,'Four-way split')]:
    grid(s,x,2.25,2.65,parts)
    text(s,label,x-.4,5.12,3.45,.6,27,True,True)
bottom(s, 'Keep the same total PEs; test which mode finishes the work sooner.')

s = slide('Success means less time with the same resources', 45,
    'Our next steps are to implement the split modes, map work across the cores and compare against the fixed baseline. We will keep the total PE budget and aggregate buffers equal, state bandwidth assumptions and include switching, routing and reduction costs. We will check correctness as well as total completion time and report regressions alongside wins. Whole-fabric utilization includes every idle core. The current simulator assumes ideal local operand availability, so its array-boundary word counters are not DRAM traffic. The key conclusion from Phase 1 is that low utilization has identifiable causes. Phase 2 tests whether adaptive modes can reduce the resulting execution time without hidden extra resources.',
    'Original proposal, slides 7–8; docs/architecture.md; proposed Phase 2 evaluation')
for y,num,line in [(2.0,'1','Implement the split modes'),(3.25,'2','Map work across the cores'),(4.5,'3','Compare against the fixed baseline')]:
    text(s,num,.95,y,.7,.7,34,True)
    text(s,line,2.0,y,10.3,.75,31)
bottom(s, 'Same workloads. Same PE and buffer budgets. Fewer total cycles.')

assert sum(n[1] for n in NOTES)==600
assert len(P.slides)==9
for sl in P.slides:
    for sh in sl.shapes:
        assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=P.slide_width and sh.top+sh.height<=P.slide_height
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                if para.text:
                    assert para.font.color.rgb==RGBColor.from_string(BLACK)
P.save(ROOT/'ShapeShift_Phase1_10min.pptx')
md=['# ShapeShift — 10-minute speaker notes','','Nine slides, 600 seconds total. All slide text is black; blue and teal are diagram accents.','']
elapsed=0
for i,(title,seconds,note,source) in enumerate(NOTES,1):
    end=elapsed+seconds
    md.extend([f'## {i}. {title}',f'**Timing: {elapsed//60}:{elapsed%60:02d}–{end//60}:{end%60:02d} ({seconds} seconds)**','',note,'',f'Sources: {source}',''])
    elapsed=end
(ROOT/'docs/presentation/speaker_notes_10min.md').write_text('\n'.join(md),encoding='utf-8')
print('Created 9 slides, 10-minute notes; checked black text and slide bounds.')
