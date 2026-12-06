import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.presentation_tools'))
import fitz
from PIL import Image, ImageDraw
p=fitz.open(ROOT/'docs/course/DynamicSystolicArray_Project.pdf')
out=Image.new('RGB',(1500,900),'#dddddd')
for i,page in enumerate(p):
    pix=page.get_pixmap(matrix=fitz.Matrix(.7,.7))
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    im.thumbnail((490,280))
    out.paste(im,((i%3)*500,(i//3)*300))
out.save(ROOT/'docs/presentation/original_contact_sheet.png')
print(len(p),'original slides rendered')
