"""Equally spaced pair prompts at seed A, including the empirical follow-up."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from plan import read,sha
from io import BytesIO
from probe import arms
columns={'joint':'Photo fusion','whole':'Whole','tessera':'Tessera','independent':'Independent','coupled':'Coupled','reference':'SANA-Sprint'}
im=Image.new('RGB',(1490,1760),'#f6f4ec')
draw=ImageDraw.Draw(im)
def label(x,y,s,size=17):draw.text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#173e41')
for j,title in enumerate(columns.values()):label(16+244*j,12,title)
hashes={**read('natural_hashes'),**read('empirical/natural_hashes')}
rows=read('natural')
for i in range(6):
    k=f'{i*8:02d}-0'
    y=46+i*280
    label(16,y,rows[i*8]['text'],16)
    for j,m in enumerate(columns):
        path=Path('empirical' if m in arms else '.','natural',m,k+'.png')
        raw=path.read_bytes()
        assert sha(raw)==hashes[m][k][0]
        im.paste(Image.open(BytesIO(raw)).resize((236,236),Image.Resampling.LANCZOS),(16+244*j,y+27))
label(16,1722,'Seed A    /    COCO and LVIS annotations CC BY 4.0    /    Adapted art CC BY-SA 2.0    /    Source credits in natural.zip',14)
im.save('overview.jpg',quality=90)
