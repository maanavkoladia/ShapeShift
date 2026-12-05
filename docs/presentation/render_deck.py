import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.presentation_tools'))
import pymupdf as fitz
from PIL import Image, ImageDraw
p=fitz.open(ROOT/'ShapeShift_Phase1_Progress.pdf')
out=Image.new('RGB',(1920,400*((len(p)+2)//3)),'#d1d5db')
for i,page in enumerate(p):
    pix=page.get_pixmap(matrix=fitz.Matrix(1,1))
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    im.save(ROOT/f'docs/presentation/slide_{i+1:02d}.png')
    im.thumbnail((630,355)); out.paste(im,((i%3)*640,(i//3)*400))
    ImageDraw.Draw(out).text(((i%3)*640+8,(i//3)*400+365),f'Slide {i+1}',fill='black')
out.save(ROOT/'docs/presentation/contact_sheet.png')
print('Rendered',len(p),'slides')
