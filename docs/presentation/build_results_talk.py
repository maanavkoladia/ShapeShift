"""A ten-minute Phase 1 research update, with figures sourced from frozen CSVs."""
import sys, csv, json
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.presentation_tools'))
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.chart.data import CategoryChartData
from pptx.oxml.xmlchemy import OxmlElement

P=Presentation(); P.slide_width=Inches(13.333333); P.slide_height=Inches(7.5)
BLACK='000000'; BLUE='2563EB'; TEAL='008577'; GOLD='E9B949'; LIGHT='DCE8FF'; PURPLE='C8BAF0'
notes=[]

def tx(s,t,x,y,w,h,size=22,bold=False,center=False):
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=sh.text_frame
    tf.word_wrap=True
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(t.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=line
        p.font.name='Aptos'; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=RGBColor.from_string(BLACK)
        p.space_after=Pt(7)
        if center:p.alignment=PP_ALIGN.CENTER
    return sh

def rect(s,x,y,w,h,color=BLUE):
    sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=RGBColor.from_string(color); sh.line.fill.background()
    sh._element.spPr.append(OxmlElement('a:effectLst'))
    return sh

def line(s,x,y,w,color=BLACK): return rect(s,x,y,w,.012,color)

def slide(title,sub,seconds,note,source):
    s=P.slides.add_slide(P.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=RGBColor.from_string('FFFFFF')
    tx(s,title,.65,.48,12.1,.9,31,True)
    tx(s,sub,.68,1.32,12,.55,18)
    tx(s,'SHAPESHIFT  /  PHASE 1 RESULTS',.68,7.12,8,.22,9)
    tx(s,f'{len(P.slides):02d}',12.1,7.08,.55,.3,11)
    s.notes_slide.notes_text_frame.text=f'Target: {seconds} seconds\n\n{note}\n\nSources: {source}'
    notes.append((title,seconds,note,source))
    return s

def takeaway(s,t):
    line(s,.7,6.35,11.95,BLUE)
    tx(s,t,.72,6.55,11.9,.55,22,True)

@lru_cache(None)
def data(cfg):
    with (ROOT/f'results/study128/csv/gemm_{cfg}.csv').open(newline='') as f:
        return {(int(r['M']),int(r['K']),int(r['N'])):r for r in csv.DictReader(f)}

def common(cfg):return [r for r in data(cfg).values() if 'comparison' in r['categories'].split(';')]
def aggregate(cfg):
    rr=common(cfg); assert len(rr)==107
    return 100*sum(int(r['useful_macs']) for r in rr)/sum(int(r['capacity_pe_cycles']) for r in rr),sum(int(r['cycles']) for r in rr)/1e6

def grid(s,x,y,w,h,rows=1,cols=1):
    for r in range(8):
        for c in range(8):
            gx=.08 if cols==2 and c>=4 else 0; gy=.08 if rows==2 and r>=4 else 0
            cw=(w-.08)/8; ch=(h-.08)/8
            rect(s,x+c*cw+gx,y+r*ch+gy,cw-.025,ch-.025,BLUE if rows==1 or r<4 else TEAL)

def linechart(s,categories,series,x,y,w,h):
    cd=CategoryChartData(); cd.categories=categories
    for name,values,color in series:cd.add_series(name,values)
    chart=s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS,Inches(x),Inches(y),Inches(w),Inches(h),cd).chart
    chart.has_legend=True; chart.legend.position=XL_LEGEND_POSITION.BOTTOM; chart.legend.include_in_layout=False
    chart.legend.font.name='Aptos'; chart.legend.font.size=Pt(15); chart.legend.font.color.rgb=RGBColor.from_string(BLACK)
    chart.has_title=False
    for axis in [chart.category_axis,chart.value_axis]:
        axis.tick_labels.font.name='Aptos'; axis.tick_labels.font.size=Pt(14); axis.tick_labels.font.color.rgb=RGBColor.from_string(BLACK)
        axis.format.line.color.rgb=RGBColor.from_string(BLACK)
    chart.value_axis.minimum_scale=0; chart.value_axis.maximum_scale=80; chart.value_axis.major_unit=20
    chart.value_axis.tick_labels.number_format='0"%"'
    chart.value_axis.has_major_gridlines=True
    chart.value_axis.major_gridlines.format.line.color.rgb=RGBColor.from_string('DCE8FF')
    chart.value_axis.major_gridlines.format.line.width=Pt(.6)
    for ss,(_,_,color) in zip(chart.series,series):
        ss.format.line.color.rgb=RGBColor.from_string(color); ss.format.line.width=Pt(2.5)
        ss.marker.style=XL_MARKER_STYLE.CIRCLE; ss.marker.size=6
        ss.marker.format.fill.solid(); ss.marker.format.fill.fore_color.rgb=RGBColor.from_string(color)
        ss.marker.format.line.color.rgb=RGBColor.from_string(color)
    return chart

# Opening: restore the original team identity and a brief project reminder.
s=slide('ShapeShift','',20,
    'Identify the project, course and team. This is the Phase 1 results update, following the original proposal.',
    'Original DynamicSystolicArray_Project.pptx title slide')
tx(s,'Improving Systolic\nArray Utilization',.75,1.85,7.3,1.7,38,True)
tx(s,'ECE 382N • Group 17',.78,4.02,7,.6,26,True)
tx(s,'Ibraheem Moin\nMaanov Koladia\nMazen Hassouna',.78,4.87,7,1.55,24)
grid(s,9.1,2.1,2.4,2.4,2,2)
tx(s,'Phase 1 results',8.65,4.95,3.4,.6,24,True,True)

s=slide('Project reminder: observe first, then adapt',
    'Goal: improve useful work and reduce cycles without adding MAC processing elements',35,
    'Phase 1 measures how matrix shape, array dimensions and buffer limits affect utilization and completion time. Phase 2 uses that evidence to choose combined or split modes within the same total PE budget. Current results are fixed-array measurements, not demonstrated split-mode speedups.',
    'Original proposal, slides 5–8; docs/architecture.md')
tx(s,'NOW · PHASE 1',.85,2.15,5.4,.45,18,True)
tx(s,'Observe where the\nfixed array loses capacity',.85,2.9,5.4,1.3,29,True)
tx(s,'Vary GEMM shape, array dimensions\nand available buffering.',.85,4.6,5.4,1.05,23)
tx(s,'NEXT · PHASE 2',7.05,2.15,5.4,.45,18,True)
tx(s,'Choose an array mode\nthat fits the workload',7.05,2.9,5.4,1.3,29,True)
tx(s,'Combined, two-way or four-way modes\nwith the same total PE budget.',7.05,4.6,5.4,1.05,23)
takeaway(s,'When should one 128×128 array operate as several smaller cores?')

# Results sequence retained from the accepted ten-slide deck.
s=slide('The workload changes—even when the hardware does not',
    'Illustrative layer shapes: short streams, long streams and awkward dimensions',55,
    'Assume the audience has already seen the proposal: our goal remains a shape-adaptive array with the same total compute budget. This update begins with why we chose these experiments. In a projection GEMM, M is the number of input rows: a small batch or decode-like case has few rows, whereas a long sequence has many. K and N can be large in both. Convolution mapped through im2col introduces another pattern: many output positions but dimensions such as K=147 and N=64 that do not fill a 128x128 tile evenly. The workload script contains all these illustrative cases. They are motivated by layer dimensions, not extracted framework traces; actual frameworks can batch, fuse or split kernels differently. We therefore include controlled sweeps to separate effects that realistic examples combine.',
    'experiments/study128/workloads.py: PROJECTIONS, SMALL_BATCH_M, LONG_PROMPT_M, DNN')
tx(s,'WORKLOAD PATTERN',.75,2.0,3.2,.4,14,True)
tx(s,'EXAMPLE (M, K, N)',4.2,2.0,4.2,.4,14,True)
tx(s,'WHAT WE NEED TO TEST',9.0,2.0,3.6,.4,14,True)
for y,name,shape,why in [(2.65,'Small-batch projection','(1, 4096, 4096)','Short-stream overhead'),(3.75,'Long-sequence projection','(2048, 4096, 4096)','Wave length and buffering'),(4.85,'CNN stem, via im2col','(12544, 147, 64)','Uneven rows and columns')]:
    line(s,.75,y-.2,11.8,LIGHT)
    tx(s,name,.75,y,3.3,.8,22,True); tx(s,shape,4.2,y,4.3,.7,24); tx(s,why,9,y,3.5,.8,22)
takeaway(s,'We need to separate stream length, spatial fit and buffer limits.')

# 2. A compact but concrete account of the completed experiments.
s=slide('We varied size, shape and wave length separately',
    'Cycle-level model • 66,628 baseline shapes • 107 common shapes across 18 configurations',65,
    'The earlier 64x64 study is complete; this update centers on the expanded 128x128 study. There are 66,628 baseline shapes, including the complete M,N grid from 1 to 256 at K=128. The 107 common shapes run on every configuration, so cross-configuration comparisons do not mix the full baseline dataset with a small sample. Size sweeps use square arrays from 16x16 through 256x256. Aspect-ratio sweeps hold the PE count at 16,384 using 64x256, 128x128 and 256x64. Wave lengths range from 32 to 1024 rows. Size and shape studies each have a fixed-wave policy and a fixed-buffer policy. The latter caps A-input and output buffers at 16,384 words each and adjusts wave length to fit. These overlapping studies yield 18 distinct configurations. Results come from the cycle-level fixed model; saved validation passes, including direct checks of cached-wave composition.',
    'experiments/study128/configs.py; workloads.py; validation/validation_report.json')
for y,label,values,why in [(2.1,'ARRAY SIZE','16² → 32² → 64² → 128² → 256²','How much does a larger array buy us?'),(3.3,'ARRAY SHAPE','64×256     128×128     256×64','Does aspect ratio help at the same PE count?'),(4.5,'WAVE LENGTH','32 → 64 → 128 → 256 → 512 → 1024','Can longer streams amortize the overhead?')]:
    tx(s,label,.78,y,2.2,.4,15,True)
    tx(s,values,3.1,y-.02,9.2,.5,26,True)
    tx(s,why,3.1,y+.55,9.2,.45,20)
takeaway(s,'Two controls: fixed wave length, then fixed A-input and output buffer budgets.')

# 3. Two actual cases demonstrate different loss mechanisms.
s=slide('Loading and empty columns waste capacity differently',
    '128×128 array, wave_rows=128 • Each bar accounts for 100% of available PE-cycles',60,
    'The bars use the measured capacity components, normalized by all physical PEs times total cycles. In the aligned case, every row and column participates, but only 25.1% of capacity performs useful MACs: weight loading takes 25.1% and pipeline fill/drain accounts for 49.8%. The narrow case uses M=1024,K=128,N=8; most columns never compute in each wave. Increasing the total stream length does not make those missing columns useful. This distinction matters for the design: longer streams address repeated temporal overhead, whereas adapting effective width targets spatial waste. Weight loading is serial and every output drains through the full physical height in our model. These fractions describe idle PE-cycle capacity, not successive wall-clock phases, and they are not a universal accelerator efficiency limit.',
    'results/study128/csv/gemm_128x128_w128.csv; docs/architecture.md')
components=[('Useful MACs','cap_useful_macs',BLUE),('Weight loading','cap_preload_idle',GOLD),('Fill / drain','cap_exec_temporal_idle',PURPLE),('Unused columns','cap_spatial_unused_cols',LIGHT)]
for y,label,shape in [(2.4,'Aligned\n(128, 128, 128)',(128,128,128)),(4.1,'Narrow output\n(1024, 128, 8)',(1024,128,8))]:
    rr=data('128x128_w128')[shape]; cap=int(rr['capacity_pe_cycles']); x=3.4
    tx(s,label,.78,y,2.5,1.1,22,True)
    for name,key,col in components:
        frac=int(rr[key])/cap; width=8.8*frac
        if width>0:
            rect(s,x,y+.05,width,.65,col)
            if frac>.14:tx(s,f'{frac*100:.1f}%',x+.04,y+.21,width-.08,.3,18,True,True)
        x+=width
    tx(s,f"Useful work: {100*float(rr['mac_utilization']):.1f}%",3.4,y+.86,8.8,.4,19,True)
for i,(name,key,col) in enumerate(components):
    xx=.9+i*3.1; rect(s,xx,5.66,.18,.18,col); tx(s,name,xx+.3,5.6,2.7,.4,16)
takeaway(s,'The mapper needs to distinguish empty columns from short-stream overhead.')

# 4. Dimension-specific tails, no wall of numbers.
s=slide('Crossing a tile boundary creates a costly tail',
    '128 → 129 on one axis; other axes stay at 128 • Aligned baseline: 25.10% utilization',60,
    'The aligned reference has 25.10% overall utilization and takes 510 cycles. Increasing M creates an extra wave with only one input row. Increasing K creates a second K tile with only one active row, while sums still drain through all 128 physical rows. Increasing N creates a second N tile with only one active column. The costs are not identical: the K tail doubles total time, while the M and N examples take 893 cycles. The useful work increases by only 1/128, under one percent, in each case. That is why the workload generator probes 127/128/129 and other boundaries rather than testing only powers of two. These examples tell us what to test in a smaller-core mode; they do not yet demonstrate that a concurrent split removes the cost.',
    'results/study128/csv/gemm_128x128_w128.csv: aligned and three trace_case tails')
for x,axis,shape,cause in [(.8,'M → 129',(129,128,128),'One-row extra wave'),(4.95,'K → 129',(128,129,128),'One active row in the tail'),(9.1,'N → 129',(128,128,129),'One active column in the tail')]:
    rr=data('128x128_w128')[shape]
    tx(s,axis,x,2.2,3.5,.5,26,True)
    tx(s,f"{100*float(rr['mac_utilization']):.2f}%",x,3.12,3.5,.9,44,True)
    tx(s,f"510 → {int(rr['cycles']):,} cycles",x,4.25,3.5,.5,23)
    tx(s,cause,x,5.12,3.5,.8,20)
takeaway(s,'Less than 1% more work can trigger 75–100% more cycles in this baseline.')

# 5. Wave sweep from actual CSVs, three contrasting M values.
s=slide('Longer waves help long sequences—not small batches',
    '128×128 array • Same projection dimensions: K=N=4096 • Overall utilization',65,
    'Each line changes only the number of streamed rows M while using the same K=N=4096 projection. All six wave limits come directly from the experiment CSVs. The long-sequence case climbs as longer waves amortize repeated preload and fill/drain. The M=1 and M=32 lines are flat: even the shortest tested wave accommodates those rows, so more buffering cannot help them. For M=2048, going from wave_rows=128 to 1024 cuts total cycles from 8,355,840 to 2,879,488 and raises utilization from 25.1% to 72.8%. That requires eight times the capacity in each input and output buffer. For a future mapper, wave length is therefore a resource-dependent decision, and short streams remain a reason to test a different execution organization.',
    'results/study128/csv/gemm_128x128_w{32,64,128,256,512,1024}.csv')
waves=[32,64,128,256,512,1024]
series=[]
for m,col in [(2048,BLUE),(32,TEAL),(1,BLACK)]:
    vals=[100*float(data(f'128x128_w{w}')[(m,4096,4096)]['mac_utilization']) for w in waves]
    series.append((f'M = {m:,}',vals,col))
linechart(s,[str(w) for w in waves],series,.75,2.0,8.1,3.9)
tx(s,'Wave length (rows)',3.05,5.94,4,.3,16,center=True)
tx(s,'For M = 2,048',9.2,2.35,3.4,.5,22,True)
tx(s,'8.36 M → 2.88 M',9.2,3.08,3.4,.5,25,True)
tx(s,'cycles, w=128 → 1024',9.2,3.65,3.4,.7,19)
tx(s,'8× larger buffers',9.2,4.7,3.4,.6,24,True)
takeaway(s,'More buffering addresses long streams; it does not solve short-stream inefficiency.')

# 6. Show utilization and completion side by side, no misleading secondary axis.
s=slide('Smaller arrays are busier—but take longer to finish',
    'Same 107 GEMMs • Fixed wave_rows=128 • Different array sizes have different PE counts',65,
    'Here the workload set is identical across every array. Weighted utilization is total useful MACs divided by total PE-cycle capacity, while total cycles sums completion times over the 107 cases. Small arrays amortize their shorter pipelines better and have higher utilization, but supply fewer processing elements. The 16x16 array reaches about 71.8% utilization and takes 2.26 billion cycles; the 256x256 array reaches only 13.2% but takes 48.1 million. A particularly relevant comparison is 64x64 versus 128x128: the smaller array is better utilized, but takes about 2.46 times the aggregate cycles. This does not measure four concurrent 64x64 cores. It establishes why we must keep total compute resources constant and evaluate concurrent completion before claiming partitioning improves performance.',
    'results/study128 CSVs, comparison subset, square sizes with w128')
tx(s,'Array',.8,2.0,1.5,.4,18,True)
tx(s,'Weighted utilization',2.9,2.0,4.0,.4,18,True)
tx(s,'Total cycles (millions)',7.6,2.0,4.9,.4,18,True)
for i,a in enumerate([16,32,64,128,256]):
    y=2.7+i*.64; u,c=aggregate(f'{a}x{a}_w128')
    tx(s,f'{a}×{a}',.8,y,1.7,.4,22,a==128)
    rect(s,2.9,y+.04,2.8*u/80,.3,BLUE)
    tx(s,f'{u:.1f}%',5.92,y,1.3,.4,20,a==128)
    rect(s,7.6,y+.04,3.2*c/2300,.3,TEAL)
    tx(s,f'{c:,.1f}',11.0,y,1.6,.4,20,a==128)
takeaway(s,'Four smaller cores must earn a speedup together; per-core utilization is insufficient.')

# 7. Three real layer-inspired cases, with exact cycle counts and no winner generalization.
s=slide('Equal PE count, different shapes, different winners',
    'Layer-inspired cases • 16,384 PEs each • w=128 • Total cycles; highlighted cell is fastest',65,
    'These three layer-inspired cases are in the common comparison set. A 1x1 CNN expansion with small K=64 benefits from the shorter 64-row, wider array. A stem convolution with N=64 and K=147 benefits from the 256-row, 64-column array because it avoids a second K tile. A 3x3 layer with N=128 favors the square array. The precise counts are taken from the fixed-wave CSVs. This is stronger evidence than comparing different PE budgets: geometry alone changes the best configuration. However, buffer requirements still differ under fixed wave length, and the next slide controls them. These rectangles are separate monolithic arrays; 64x256 and 256x64 are not assumed to be realizable merely by cutting a physical 128x128 square. The result motivates shape-aware mapping rather than prescribing a physical routing topology.',
    'results/study128 CSVs: 64x256_w128, 128x128_w128, 256x64_w128; workloads.py DNN')
cols=[4.8,7.45,10.1]
for x,label in zip(cols,['64×256','128×128','256×64']):tx(s,label,x,2.05,2.2,.5,24,True,True)
cases=[('CNN 1×1 expansion',(3136,64,256)),('CNN stem',(12544,147,64)),('CNN 3×3 layer',(784,1152,128))]
for i,(label,key) in enumerate(cases):
    y=2.95+i*.99; values=[int(data(cfg)[key]['cycles']) for cfg in ['64x256_w128','128x128_w128','256x64_w128']]
    tx(s,label,.8,y,3.7,.4,22,True)
    tx(s,f'(M,K,N) = {key}',.8,y+.43,3.9,.4,16)
    for x,v in zip(cols,values):
        if v==min(values):rect(s,x-.08,y-.03,2.35,.73,LIGHT)
        tx(s,f'{v:,}',x,y+.1,2.2,.45,25,v==min(values),True)
takeaway(s,'No single aspect ratio wins these cases; the workload must guide the choice.')

# 8. Buffer policy as an essential control, all counts derived from saved winners.
s=slide('Buffer limits change which shape wins',
    'Fixed-buffer policy: cap both A-input and output storage at 16,384 words each',60,
    'The top row repeats the equal-PE comparison with wave_rows fixed at 128. The two rectangles need asymmetric buffers: 8,192/32,768 words or 32,768/8,192 words, compared with 16,384/16,384 for the square. The bottom row caps each buffer at 16,384 words, so the rectangles drop to wave_rows=64 while the square stays at 128. The square rises from 11 sole wins to 75, and the tall rectangle goes from 10 to zero. This does not establish that the square always wins: the wide rectangle still has 13 sole wins. The key lesson is experimental fairness. A candidate shape can lose its advantage when the wave length must fit the available storage. Future split modes must share an aggregate budget rather than silently receiving a full buffer allocation per core.',
    'results/study128/derived/equal_pe_winners.csv; experiments/study128/configs.py')
with (ROOT/'results/study128/derived/equal_pe_winners.csv').open(newline='') as f: winners=list(csv.DictReader(f))
counts={}
for policy in ['fixed_wave','fixed_buffer']:
    rr=[r for r in winners if r['policy']==policy]; assert len(rr)==107
    counts[policy]=[sum(r['winner'].startswith(prefix) for r in rr) for prefix in ['64x256','128x128','256x64','tie:']]
colors=[TEAL,BLUE,GOLD,PURPLE]
tx(s,'Fastest cases out of 107; ties counted separately',4.25,1.98,8,.35,18)
for y,policy,label,desc in [(2.45,'fixed_wave','Fixed wave length','All arrays: w=128'),(4.15,'fixed_buffer','Fixed buffer budget','Rectangles: w=64; square: w=128')]:
    tx(s,label,.8,y,3.4,.5,23,True); tx(s,desc,.8,y+.58,3.4,.8,17)
    x=4.25
    for count,col in zip(counts[policy],colors):
        width=8.0*count/107
        if count:
            rect(s,x,y+.08,width,.65,col)
            tx(s,str(count),x,y+.24,width,.35,19,True,True)
        x+=width
for i,(label,col) in enumerate(zip(['64×256','128×128','256×64','Ties'],colors)):
    x=1.25+i*3; rect(s,x,5.65,.2,.2,col); tx(s,label,x+.32,5.58,2.3,.4,18)
takeaway(s,'Fair comparison requires equal buffer budgets—not just equal numbers of PEs.')

# 9. Synthesis of the findings, explicit proposals rather than claimed gains.
s=slide('The data gives us three priorities for the mapper',
    'Design implications from Phase 1; split-mode benefits still need to be measured',55,
    'This is the transition from results to the architecture. First, short M and thin K/N tails motivate testing smaller effective subarrays that reduce traversal costs or fit the active dimensions. Second, large M benefits from overhead amortization, so combined modes and longer feasible waves remain candidates rather than splitting everything. Third, storage limits must be applied before ranking modes, because they can alter the attainable wave length and the preferred shape. M is temporal in this stationary-RHS model, K maps to rows, and N to columns. These are candidate features and experiments, not thresholds learned from the current dataset. A mapper must also know whether it can distribute enough work to keep multiple cores active and what broadcast or reduction is required.',
    'results/study128/analysis.md §§3–7; proposed Phase 2 implications')
for y,evidence,action in [(2.2,'Short streams and thin tails','Test smaller effective subarrays'),(3.5,'Long streams amortize overhead','Retain combined / longer-wave options'),(4.8,'Buffer limits change the winner','Rank only modes that fit the budget')]:
    tx(s,evidence,.85,y,5.1,.8,25,True)
    tx(s,'→',6.1,y,.6,.6,28,True)
    tx(s,action,7.0,y,5.4,.9,25)
takeaway(s,'Choose by shape, tails and available buffering—not matrix size alone.')

# 10. Concrete next hypothesis and experiment, not a second proposal recap.
s=slide('Can four cores beat one under the same budget?',
    'Hypothesis: concurrent smaller cores recover enough idle capacity to offset their overhead',50,
    'The next experiment is the actual project hypothesis, which the fixed-array study cannot answer. Implement the same 16,384-PE fabric as one 128x128 array or four concurrent 64x64 cores, with two-way modes as additional candidates. Hold aggregate A-input and output buffer budgets constant and explicitly account for delivery bandwidth, switching and any partial-sum reduction. Prioritize the short-stream, narrow and tail cases identified by Phase 1, and keep aligned long streams as a control. Compare combined-only, always-split and adaptive choices on the same workloads, including held-out shapes. The primary outcome is end-to-end completion cycles; whole-fabric utilization must include idle cores. We have identified why and where fixed arrays waste capacity. The next milestone is to establish whether a concurrent, resource-matched split actually recovers it.',
    'Original proposal, slides 6–8; proposed Phase 2 experiment based on the collected data')
grid(s,1.2,2.25,2.45,2.45)
tx(s,'1 × 128×128',.9,4.98,3.1,.5,24,True,True)
tx(s,'vs.',4.2,3.1,.9,.6,26,True)
grid(s,5.5,2.25,2.45,2.45,2,2)
tx(s,'4 × 64×64',5.2,4.98,3.1,.5,24,True,True)
tx(s,'Hold constant',9.0,2.3,3.5,.5,24,True)
tx(s,'Total PEs\nAggregate buffers\nInput workloads',9.0,3.08,3.5,1.6,24)
tx(s,'Include routing + switching costs',9.0,5.05,3.5,.8,18)
takeaway(s,'Success is fewer total cycles, including the costs of running the cores together.')

durations=[20,35,50,60,55,55,60,60,60,55,45,45]
assert len(notes)==12 and sum(durations)==600
# The rehearsal guide explains the slides; it is intentionally not a speaking script.
import re
guide=(ROOT/'docs/presentation/rehearsal_guide.md').read_text(encoding='utf-8')
sections=re.split(r'^## \d+\. .*$',guide,flags=re.MULTILINE)[1:]
assert len(sections)==12
for i,(title,old_duration,note,source) in enumerate(notes):
    explanation=sections[i].strip()
    notes[i]=(title,durations[i],explanation,source)
    P.slides[i].notes_slide.notes_text_frame.text=f'Target: {durations[i]} seconds\n\n{explanation}\n\nSources: {source}'
assert counts['fixed_wave']==[21,11,10,65],counts
assert counts['fixed_buffer']==[13,75,0,19],counts
for sl in P.slides:
    for sh in sl.shapes:
        assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=P.slide_width and sh.top+sh.height<=P.slide_height
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                if p.text: assert p.font.color.rgb==RGBColor.from_string(BLACK)
dest=ROOT/'ShapeShift_Phase1_Results_10min.pptx'; P.save(dest)
md=['# Phase 1 results — ten-minute research update','','Audience: the project proposal has already been presented. All workload examples are illustrative layer shapes, not traced kernels.','']
elapsed=0
for i,(title,duration,note,source) in enumerate(notes,1):
    end=elapsed+duration
    md.extend([f'## {i}. {title}',f'**{elapsed//60}:{elapsed%60:02d}–{end//60}:{end%60:02d}**','',note,'',f'Sources: {source}',''])
    elapsed=end
(ROOT/'docs/presentation/results_talk_notes.md').write_text('\n'.join(md),encoding='utf-8')
print('Built 12-slide results talk; 600-second timing; rehearsal explanations embedded; data assertions passed.')
