from pathlib import Path
p=Path('docs/presentation/build_deck.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace('from pptx.enum.text import PP_ALIGN','from pptx.enum.text import PP_ALIGN\nfrom pptx.oxml.xmlchemy import OxmlElement')
s=s.replace('    sh.adjustments[0]=.08','    sh.adjustments[0]=.08\n    sh._element.spPr.append(OxmlElement("a:effectLst"))')
s=s.replace("Inches(.75),Inches(1.72),width=Inches(11.85)","Inches(1.9),Inches(1.72),width=Inches(9.5)")
s=s.replace("text(s,'Single 64×64: 38.1% utilization, 266.1 M cycles\\nSingle 128×128: 23.4% utilization, 108.3 M cycles',.9,5.8,11.7,.4,15)","text(s,'A single 64×64 array has one quarter the PEs of a 128×128 array.',.9,5.77,11.7,.35,17,True,color=MUTED)")
s=s.replace("            box(s,x+c*(ww+.10),y+r*(hh+.10),ww,hh,colors[(r*nc+c)%4],colors[(r*nc+c)%4])",'''            bx=x+c*(ww+.10); by=y+r*(hh+.10)
            col=colors[(r*nc+c)%4]
            for gr in range(8//nr):
                for gc in range(8//nc):
                    cw=ww/(8//nc); ch=hh/(8//nr)
                    cell=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx+gc*cw), Inches(by+gr*ch), Inches(cw-.025), Inches(ch-.025))
                    cell.fill.solid(); cell.fill.fore_color.rgb=RGBColor.from_string(col)
                    cell.line.fill.background()
                    cell._element.spPr.append(OxmlElement('a:effectLst'))''')
p.write_text(s,encoding='utf-8')
g=Path('.gitignore')
s=g.read_text()
if '.presentation_tools/' not in s:g.write_text(s.rstrip()+'\n.presentation_tools/\n',encoding='utf-8')
