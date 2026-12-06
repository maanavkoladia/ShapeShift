"""Build an editable Phase 1 progress deck from the frozen experiment CSVs.
Run from the repository root: py -3.12 docs/presentation/build_deck.py
Requires python-pptx and Pillow in .presentation_tools or the Python environment.
"""
import sys, csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.presentation_tools'))
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image
OUT=ROOT/'docs/presentation'
OUT.mkdir(exist_ok=True)
P=Presentation()
P.slide_width=Inches(13.333333)
P.slide_height=Inches(7.5)
BG='F8FAFC'; INK='102033'; BLUE='2563EB'; MUTED='64748B'; LINE='E2E8F0'; GREEN='0D9488'; AMBER='D97706'
notes=[]
def box(s,x,y,w,h,fill='FFFFFF',line=LINE):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),Inches(y),Inches(w),Inches(h))
    sh.adjustments[0]=.08
    sh._element.spPr.append(OxmlElement("a:effectLst"))
    sh.fill.solid(); sh.fill.fore_color.rgb=RGBColor.from_string(fill)
    sh.line.color.rgb=RGBColor.from_string(line)
    return sh

def text(s,txt,x,y,w,h,size=18,bold=False,color=INK,align=None):
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=sh.text_frame; tf.word_wrap=True
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(txt.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line; p.font.name='Aptos'; p.font.size=Pt(size); p.font.bold=bold
        p.font.color.rgb=RGBColor.from_string(color); p.space_after=Pt(7)
        if align is not None: p.alignment=align
    return sh

def slide(tag,title,source,note):
    s=P.slides.add_slide(P.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=RGBColor.from_string(BG)
    text(s,tag.upper(),.65,.32,11,.25,10,True,BLUE)
    text(s,title,.65,.78,12,.85,28,True)
    box(s,.65,7.04,12,.012,LINE,LINE)
    text(s,source,.65,7.13,11.4,.21,8,color=MUTED)
    text(s,str(len(P.slides)),12.12,7.10,.55,.25,10,color=MUTED,align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text=note+'\n\nSources: '+source
    notes.append((title,note,source))
    return s

def takeaway(s,txt):
    box(s,.65,6.25,12,.59,'EAF1FF','D5E2FF')
    text(s,txt,.88,6.39,11.55,.35,17,True)

def card(s,x,y,w,h,title,body,accent=BLUE):
    box(s,x,y,w,h)
    text(s,title,x+.22,y+.22,w-.44,.65,20,True,accent)
    text(s,body,x+.22,y+1.03,w-.44,h-1.13,17)

def table(s,headers,rows,x=.75,y=2,w=11.8,row_h=.62,widths=None):
    widths=widths or [w/len(headers)]*len(headers)
    for ri,row in enumerate([headers]+rows):
        xx=x
        for ci,val in enumerate(row):
            box(s,xx,y+ri*row_h,widths[ci]-.035,row_h-.045,BLUE if ri==0 else 'FFFFFF',BLUE if ri==0 else LINE)
            text(s,str(val),xx+.12,y+ri*row_h+.13,widths[ci]-.25,row_h-.15,15,ri==0,'FFFFFF' if ri==0 else INK)
            xx+=widths[ci]

def grid(s,x,y,w,h,nr=1,nc=1):
    colors=[BLUE,GREEN,'7C3AED',AMBER]
    for r in range(nr):
        for c in range(nc):
            ww=(w-.10*(nc-1))/nc; hh=(h-.10*(nr-1))/nr
            bx=x+c*(ww+.10); by=y+r*(hh+.10)
            col=colors[(r*nc+c)%4]
            for gr in range(8//nr):
                for gc in range(8//nc):
                    cw=ww/(8//nc); ch=hh/(8//nr)
                    cell=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx+gc*cw), Inches(by+gr*ch), Inches(cw-.025), Inches(ch-.025))
                    cell.fill.solid(); cell.fill.fore_color.rgb=RGBColor.from_string(col)
                    cell.line.fill.background()
                    cell._element.spPr.append(OxmlElement('a:effectLst'))

def getrows(cfg):
    with (ROOT/f'results/study128/csv/gemm_{cfg}.csv').open(newline='') as f:return list(csv.DictReader(f))
DATA=getrows('128x128_w128')
D={(int(r['M']),int(r['K']),int(r['N'])):r for r in DATA}
def comparison(cfg):return [r for r in getrows(cfg) if 'comparison' in r['categories'].split(';')]
def agg(cfg):
    rr=comparison(cfg); assert len(rr)==107
    return 100*sum(int(r['useful_macs']) for r in rr)/sum(int(r['capacity_pe_cycles']) for r in rr),sum(int(r['cycles']) for r in rr)
report=json.loads((ROOT/'results/study128/validation/validation_report.json').read_text())
assert report['status']=='pass' and len(DATA)==66628

s=slide('ECE 382N • Group 17 • Phase 1 progress','Improving Systolic Array Utilization','Original proposal, slides 5–8; results/study128/analysis.md',
'The project goal is to partition a 128 by 128 array into cooperating or independent subarrays while preserving 16,384 total MAC PEs. Current evidence comes only from fixed arrays. The reconfigurable architecture and its mapper are the next phase. Authors retained from the original proposal.')
text(s,'Same compute resources.\nA better fit for each GEMM.',.8,1.95,6.1,1.5,34,True)
text(s,'Ibraheem Moin • Maanov Koladia\nMazen Hassouna\n\nFixed-array evidence → shape-adaptive design',.8,3.8,6,1.6,19,color=MUTED)
grid(s,7.4,2.05,1.9,2.4); text(s,'→',9.5,2.9,.6,.6,30,True,BLUE); grid(s,10.25,2.05,2,2.4,2,2)
text(s,'1 × 128×128',7.25,4.75,2.4,.4,18,True,align=PP_ALIGN.CENTER)
text(s,'4 × 64×64',10.03,4.75,2.5,.4,18,True,align=PP_ALIGN.CENTER)
takeaway(s,'Research question: when can partitioning recover idle capacity and reduce total cycles?')

s=slide('Project status','We are in Phase 1: characterize the fixed baseline','Original proposal, slides 5–8; repository contents',
'The original Phase 1 proposed 8/16/32/64 array characterization and heatmaps. Completed work includes a 64x64 study and an expanded 128x128 baseline, with 16 through 256 square sizes, wave lengths, and equal-PE rectangles. The current dataset is synthetic and illustrative rather than extracted framework traces. Phase 2 has not been implemented. Phase 1 collection is complete for the present study, while design interpretation continues.')
card(s,.7,1.95,3.85,3.85,'1  CHARACTERIZE • CURRENT','Build a clocked model\nSweep GEMM shapes\nMeasure cycles and utilization\nExplain where capacity is lost')
card(s,4.75,1.95,3.85,3.85,'2  DESIGN • NEXT','Add combined / split modes\nDefine routes and buffers\nMap tiles to concurrent cores\nAccount for switching costs',GREEN)
card(s,8.8,1.95,3.85,3.85,'3  EVALUATE • PLANNED','Same total PE budget\nSame aggregate buffers\nSame input workloads\nCompare end-to-end cycles',AMBER)
takeaway(s,'The baseline study is complete; measured reconfiguration gains remain a Phase 2 deliverable.')

s=slide('Method','What the simulator actually measures','systolic/model.py; docs/architecture.md',
'This is a register-level Python model, not RTL or measured FPGA hardware. Activations move right and partial sums move down one registered hop per clock. Each wave loads weights, then executes and drains; waves do not overlap. The same token operations support shape-only and exact-integer numerical modes. Overall utilization includes all physical PEs and all preload and execution clocks.')
text(s,'A[M×K] × B[K×N] → C[M×N]',.8,1.65,11.7,.65,30,True,align=PP_ALIGN.CENTER)
card(s,.75,2.6,3.8,2.45,'K → physical rows','Small K / K tails leave rows without useful MACs.')
card(s,4.77,2.6,3.8,2.45,'N → physical columns','Small N / N tails leave columns without useful MACs.')
card(s,8.79,2.6,3.8,2.45,'M → streamed rows','Short waves spend more time loading and filling / draining.')
text(s,'Overall utilization = useful MACs ÷ (all physical PEs × total cycles)',.9,5.45,11.6,.5,22,True)
takeaway(s,'Spatial fit alone is insufficient: time spent loading and draining also reduces utilization.')

s=slide('Completed work','A validated dataset for explaining shape sensitivity','results/baseline64/analysis.md; results/study128/validation/validation_report.json',
'The original 64x64 study covers 50,071 unique GEMMs. The 128x128 baseline contains 66,628 unique GEMMs, including the exhaustive 65,536-point M,N grid at K=128. A 107-shape subset is evaluated on all 18 configurations, producing 68,447 GEMM-configuration rows. Exact measured-wave memoization is checked against direct simulation. Saved validation status is PASS; it has not been rerun for this presentation. DNN and LLM dimensions are illustrative, not traced production kernels.')
for x,num,label in [( .75,'66,628','Baseline GEMM shapes'),(4.78,'18','Array / wave configurations'),(8.81,'107','Common comparison shapes')]:
    box(s,x,1.95,3.75,1.55); text(s,num,x+.2,2.15,3.35,.6,34,True,BLUE); text(s,label,x+.2,2.9,3.35,.35,16)
text(s,'Coverage',.85,3.95,5.5,.4,23,True)
text(s,'• Every M,N = 1…256 at K = 128\n• Aligned, skinny, wide and irregular shapes\n• Illustrative CNN / Transformer / LLM GEMMs',.85,4.6,5.65,1.35,18)
text(s,'Checks and artifacts',7,3.95,5.5,.4,23,True)
text(s,'• Direct-run checks of cached composition\n• MAC, output and per-PE conservation\n• CSVs, heatmaps, traces and PASS report',7,4.6,5.45,1.35,18)
takeaway(s,'Why collect this first? Mode choices should target measured failure patterns.')

s=slide('Finding 1 • Shape sensitivity','Utilization drops at wave and tile boundaries','results/study128/plots/heatmap_mn_util_cycles_128x128_K128.png; analysis.md §2',
'The heatmap is the existing measured artifact, not an interpolated reconstruction. K=128 fills all physical rows, so this grid cannot establish K-row underutilization. It isolates M stream effects and N column effects. The full baseline has mean utilization 11.490% and capacity-weighted utilization 23.033%. Those depend on the chosen workload mix and are not production estimates.')
s.shapes.add_picture(str(ROOT/'results/study128/plots/heatmap_mn_util_cycles_128x128_K128.png'),Inches(1.9),Inches(1.72),width=Inches(9.5))
takeaway(s,'Small M or N wastes capacity; crossing 128 adds a new wave or tile with substantial overhead.')

s=slide('Finding 2 • Temporal overhead','Even a perfectly aligned GEMM reaches only 25.1%','results/study128/csv/gemm_128x128_w128.csv: M=K=N=128',
'For (128,128,128), the measured counters are 510 total cycles, 128 preload cycles, 382 execution cycles and 2,097,152 useful MACs. The capacity components are normalized by 16,384 times 510 PE-cycles. Fill/drain here is idle capacity during execution, not a separate serial block of wall-clock time. There are no unused rows or columns in this example. The 25.1% is conditional on this fixed serial-loading model and w=128, not a universal systolic-array limit.')
r=D[(128,128,128)]; cap=int(r['capacity_pe_cycles'])
text(s,'128×128 array  •  M=K=N=128  •  wave_rows=128',.8,1.8,11.7,.45,21,color=MUTED)
x=.85
for key,label,col in [('cap_useful_macs','Useful MACs',GREEN),('cap_preload_idle','Weight loading',BLUE),('cap_exec_temporal_idle','Fill / drain idle',AMBER)]:
    frac=int(r[key])/cap; ww=11.65*frac
    box(s,x,2.75,ww-.04,1.25,col,col)
    text(s,f'{frac*100:.1f}%',x+.13,3.08,ww-.3,.55,30,True,'FFFFFF')
    text(s,label,x,4.22,ww-.07,.6,19,True)
    x+=ww
text(s,'510 total cycles',.9,5.3,5,.5,26,True)
text(s,'0% spatially unused capacity',6.5,5.3,5.9,.5,24,True,GREEN)
takeaway(s,'Design implication: splitting must address pipeline overhead as well as empty rows and columns.')

s=slide('Finding 3 • Tail penalties','One extra element can trigger a nearly empty tile','results/study128/csv/gemm_128x128_w128.csv; analysis.md §3',
'Each row changes one dimension from 128 to 129 while the other two remain at 128. M adds a one-row wave; K adds a one-deep K tile whose sums must still drain through all physical rows; N adds a one-column tile. These distinct mechanisms motivate dimension-specific candidate modes, but do not establish a scheduler threshold or prove speedup from splitting.')
rows=[]
for label,shape,reason in [('M: 128 → 129',(129,128,128),'Extra one-row wave'),('K: 128 → 129',(128,129,128),'127 inactive rows in tail tile'),('N: 128 → 129',(128,128,129),'127 inactive columns in tail tile')]:
    r=D[shape]; rows.append([label,f"510 → {int(r['cycles']):,}",f"25.10% → {100*float(r['mac_utilization']):.2f}%",reason])
table(s,['Change','Total cycles','Overall utilization','Why it hurts'],rows,y=2.35,row_h=.82,widths=[2.2,2.05,2.55,5])
text(s,'Controlled comparison: the other two dimensions stay at 128.',.85,1.8,11.6,.4,20,color=MUTED)
takeaway(s,'Rationale: evaluate tails explicitly; an average over aligned shapes hides the hardest cases.')

s=slide('Finding 4 • Buffer tradeoff','Longer waves help large M, but not small batches','results/study128 CSVs for 128x128_w128/256/512/1024; analysis.md §4',
'For the large projection (2048,4096,4096), longer waves reduce repeated preload/fill/drain. Buffer words per A-input and output buffer equal w times 128. The M=1 and M=32 projections with K=N=4096 are unchanged once wave_rows>=128 because each already fits into a single M wave. Buffer capacities are logical word requirements, not SRAM area estimates. No benefit from partitioning has yet been measured.')
rows=[]
for w in [128,256,512,1024]:
    rr=next(r for r in getrows(f'128x128_w{w}') if (int(r['M']),int(r['K']),int(r['N']))==(2048,4096,4096))
    rows.append([w,f'{w*128:,}',f"{int(rr['cycles'])/1e6:.2f} M",f"{float(rr['mac_utilization'])*100:.1f}%"])
text(s,'Large-M example: (M,K,N) = (2048,4096,4096)',.8,1.7,11.7,.45,22,True)
table(s,['Wave rows','Words per buffer','Total cycles','Utilization'],rows,y=2.4,row_h=.61)
text(s,'Small-M counterexample: M=1 or 32, K=N=4096 gains nothing from w > 128.',.85,5.7,11.7,.45,18,True,AMBER)
takeaway(s,'Rationale: larger buffers are one option for long streams; short streams need another strategy.')

s=slide('Finding 5 • Utilization versus performance','Smaller arrays are busier—but can take more cycles','results/study128/csv: comparison subset, 107 identical shapes, fixed wave_rows=128',
'Values are computed directly from the common 107-shape subset, avoiding the much larger baseline grid. Weighted utilization is summed MACs divided by summed capacity. Sum of cycles is dominated by large workloads. A single 64x64 array has one quarter the PEs of a 128x128 array; this is not a comparison of four concurrent 64x64 cores. Under fixed buffers the 256x256 result is 85.85M cycles, still below the 128x128 result of 108.26M; the README sentence calling it slower than the baseline is inconsistent with its own table and is not used here.')
rows=[]
for a in [16,32,64,128,256]:
    u,c=agg(f'{a}x{a}_w128'); rows.append([f'{a}×{a}',f'{a*a:,}',f'{u:.1f}%',f'{c/1e6:,.1f} M'])
table(s,['Array','Physical PEs','Weighted utilization','Sum of cycles'],rows,y=2.0,row_h=.60)
text(s,'A single 64×64 array has one quarter the PEs of a 128×128 array.',.9,5.77,11.7,.35,17,True,color=MUTED)
takeaway(s,'Rationale: preserve the full PE budget and measure concurrent completion time, not core utilization alone.')

s=slide('Finding 6 • Fair resource budgets','The preferred shape changes with the buffer policy','results/study128/analysis.md §6; derived/equal_pe_winners.csv',
'These are three monolithic fixed arrays with 16,384 PEs each, not physically demonstrated modes of the proposed 128x128 fabric. Fixed wave_rows=128 requires different A/output buffer sizes: 8192/32768, 16384/16384, 32768/8192. Fixed-buffer budgets allow at most 16384 words per buffer, producing wave_rows 64/128/64. Sole wins are over 107 common shapes; ties are shown separately. Aspect-ratio results motivate a resource-aware experiment, not a claim of reconfiguration speedup.')
table(s,['Policy / sole wins','64×256','128×128','256×64','Ties'],[
['Fixed wave: w=128',21,11,10,65],['Fixed buffer: w=64/128/64',13,75,0,19]],y=2.35,row_h=.82,widths=[4.2,1.9,1.9,1.9,1.9])
text(s,'Same PE count: 16,384',.85,1.75,11.5,.4,22,True)
text(s,'Fixed-buffer budget: 16,384 A-input words + 16,384 output words.\nThe rectangles need shorter waves to fit their longer dimension.',.85,5.0,11.6,.8,21)
takeaway(s,'Rationale: mode comparisons must hold aggregate buffers and available bandwidth constant.')

s=slide('Phase 2 concept • Proposed, not yet simulated','One 128×128 fabric, several operating modes','Original proposal, slide 6; proposed 128×128 organization',
'The conceptual building block is four 64x64 cores, preserving 16,384 MAC PEs. Candidate modes are one 128x128, two 64x128, two 128x64, and four 64x64. Each needs explicit configurable boundaries, operand routing, output handling and control. A horizontal cut through K changes partial-sum paths; independent K partitions require a reduction. The equal-PE 64x256 and 256x64 experiments are not assumed realizable by simply cutting a square fabric. No interconnect implementation, synthesis or measured split-mode speedup is claimed.')
for x,nr,nc,label,desc in [(.85,1,1,'1 × 128×128','Combined'),(3.95,2,1,'2 × 64×128','Split rows'),(7.05,1,2,'2 × 128×64','Split columns'),(10.15,2,2,'4 × 64×64','Independent cores')]:
    grid(s,x,2.25,2.25,2.25,nr,nc)
    text(s,label,x-.1,4.82,2.45,.45,20,True,align=PP_ALIGN.CENTER)
    text(s,desc,x-.1,5.4,2.45,.4,16,color=MUTED,align=PP_ALIGN.CENTER)
takeaway(s,'16,384 MAC PEs in every mode; routing, control and buffering still have hardware costs.')

s=slide('Design rationale','Match the mapping strategy to the measured loss','Measured evidence: analysis.md §§2–6; mapping strategies are proposed hypotheses',
'These are candidates to evaluate, not learned rules or demonstrated thresholds. Partitioning M or N assigns disjoint output rows or columns, so outputs need no cross-core reduction, although operands may be replicated or broadcast. Partitioning K splits the reduction dimension and needs partial-sum merging. Any gain requires enough independent work to occupy cores and adequate input/output service. A split with only one busy core can look efficient locally while wasting total-chip capacity.')
table(s,['Observed problem','Candidate experiment','Cost to include'],[
['Small M: loading / fill dominates','Try shorter-height cores','Parallel work + operand delivery'],
['Small N: columns sit idle','Narrow cores; map M tiles across cores','B broadcast / replication'],
['Small K or K tails: rows sit idle','Shallower cores; map N tiles across cores','A broadcast / replication'],
['Long M: repeated wave overhead','Keep combined mode; test longer waves','Aggregate buffer capacity'],
['Split K to expose more work','Compare against M / N partitioning','Partial-sum reduction latency']
],y=2.05,row_h=.64,widths=[4.1,4.15,3.55])
takeaway(s,'The mapper must account for data movement and all idle cores, not just how well one tile fits.')

s=slide('Evaluation plan','Measure speedup at the whole-fabric level','Original proposal, slides 7–8; proposed Phase 2 evaluation contract',
'The original proposal starts with maximizing utilization. At fixed total PE count, fixed useful MAC count and a common wall-clock interval, maximizing whole-fabric utilization is equivalent to minimizing cycles. This equivalence does not hold if utilization excludes idle cores, overhead, or uses different PE budgets. Use an oracle that enumerates legal modes as a reference, then develop a simple mapper and test on held-out shapes. Baselines should include the original combined array and always-split organization. Count multicast/replication, switching, stalls and reduction in modeled completion. DRAM traffic requires a memory model and cannot be inferred from existing array-boundary counters.')
card(s,.75,1.9,5.8,3.8,'Hold resources constant','16,384 total MAC PEs\nEqual aggregate buffer budgets\nIdentical GEMMs and assumed clock\nExplicit bandwidth and switching costs')
card(s,6.75,1.9,5.8,3.8,'Compare measured outcomes','Speedup = baseline cycles / mode cycles\nChip utilization includes idle cores\nReport wins, ties and regressions\nValidate output correctness in every mode',GREEN)
takeaway(s,'For the same work and PE count, higher whole-fabric utilization means fewer end-to-end cycles.')

s=slide('Next milestones','Turn Phase 1 evidence into a testable architecture','Original proposal, slides 6–8; proposed implementation sequence',
'No calendar dates are invented. The next deliverables are: a precise mode/routing/buffer contract; a separate multi-core model preserving the fixed model and its frozen artifacts; correctness and timing verification; mode enumeration and a simple cost-aware mapper; and matched-resource evaluation. Real traced GEMMs and RTL/synthesis are useful extensions, but are not claimed as completed work or guaranteed deliverables. Success means reductions in completion time on targeted cases without hidden resource increases, and explicit reporting of regressions.')
for i,(title,body) in enumerate([
('Define the hardware contract','Specify legal modes, routing, buffer allocation and reduction.'),
('Implement and validate split execution','Add concurrent cores; verify outputs and total-cycle accounting.'),
('Build the mapper','Enumerate legal modes, then select using shape and resource costs.'),
('Evaluate against the fixed baseline','Use the common workloads, tail cases and held-out shapes.')]):
    y=1.85+i*1.01
    box(s,.8,y,.62,.62,BLUE,BLUE); text(s,str(i+1),.99,y+.12,.3,.4,21,True,'FFFFFF')
    text(s,title,1.7,y,10.4,.4,21,True); text(s,body,1.7,y+.48,10.4,.4,17,color=MUTED)
takeaway(s,'Phase 1 identifies where capacity is lost. Phase 2 tests whether flexible modes can recover it.')

s=slide('Appendix • Interpretation and provenance','What these results establish—and what remains open','docs/architecture.md; docs/verification.txt; results/study128/validation/validation_report.json',
'All numerical results come from saved local experiment artifacts. No new benchmark sweep was run. The original proposal uses schematic 100/50/25 percent occupancy illustrations; those are not the temporal utilization metric used here. The simulator has no memory latency, SRAM conflicts, weight-load overlap or numerical overflow model. The 128x128 baseline mean is 11.490%, capacity-weighted 23.033%; the common 107-shape subset has 23.444% capacity-weighted utilization. Different workload sets must not be mixed. Source hashes bind the caches to the fixed simulator; this presentation does not modify those files.')
card(s,.75,1.9,5.8,3.95,'Established in Phase 1','Cycle-by-cycle fixed-array behavior\nShape-dependent losses and tail penalties\nBuffer / wave tradeoffs\nConsistency checks against direct runs')
card(s,6.75,1.9,5.8,3.95,'Still to demonstrate','Concurrent split-mode speedup\nRouting, reduction and switching costs\nMemory-system performance\nRTL area, power and timing',AMBER)
takeaway(s,'Existing word counters describe the array boundary; DNN / LLM shape labels are illustrative.')

P.save(ROOT/'ShapeShift_Phase1_Progress.pptx')
md=['# ShapeShift Phase 1 presentation — speaker notes','', 'Editable presentation: `../../ShapeShift_Phase1_Progress.pptx`','']
for i,(title,note,source) in enumerate(notes,1):md.extend([f'## {i}. {title}', '', note,'',f'Sources: {source}',''])
(OUT/'speaker_notes.md').write_text('\n'.join(md),encoding='utf-8')
# Check geometry, artifact readability and the key measured values.
for si,sl in enumerate(P.slides,1):
    for sh in sl.shapes:
        assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=P.slide_width+10000 and sh.top+sh.height<=P.slide_height+10000,(si,sh.name)
assert int(D[(128,128,128)]['cycles'])==510
assert int(D[(129,128,128)]['cycles'])==893
assert int(D[(128,129,128)]['cycles'])==1020
assert int(D[(128,128,129)]['cycles'])==893
assert len(Presentation(ROOT/'ShapeShift_Phase1_Progress.pptx').slides)==15
print('Created 15-slide presentation, speaker notes, checked geometry and cited data.')
