import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.presentation_tools'))
import pymupdf
from PIL import Image, ImageDraw
doc=pymupdf.open(ROOT/'ShapeShift_Phase1_Results_10min.pdf')
sheet=Image.new('RGB',(1920,1520),'white')
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(1.4,1.4))
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    im.save(ROOT/f'docs/presentation/results_slide_{i+1:02d}.png')
    im.thumbnail((630,355)); sheet.paste(im,((i%3)*640,(i//3)*380))
    ImageDraw.Draw(sheet).text(((i%3)*640+10,(i//3)*380+358),f'Slide {i+1}',fill='black')
sheet.save(ROOT/'docs/presentation/results_contact_sheet.png')
assert len(doc)==12
print('Rendered all 12 result slides.')
