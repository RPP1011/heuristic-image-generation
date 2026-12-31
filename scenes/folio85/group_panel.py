"""Verify a fixed sample of the post hoc person and object comparison."""
from plan import read,sha
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from textwrap import wrap
import io
def build():
    cases=read('natural')
    hashes={**read('natural_hashes'),**read('group85_natural_hashes')}
    order=['still','folio','together','reference']
    sheet=Image.new('RGB',(1024,2378),'#f7f5ee')
    def label(x,y,t,size=16):
        ImageDraw.Draw(sheet).multiline_text((x,y),t,spacing=1,fill='#163535',font=ImageFont.truetype('DejaVuSans-Bold.ttf',size))
    for j,m in enumerate(['Unmoved','Folio','Move together','SANA-Sprint']):label(16+250*j,6,m,21)
    for n,p in enumerate(cases[::2]):
        k=f"{p['index']:02d}-0";y=42+n*288
        label(16,y,'\n'.join(wrap(k+'   '+p['text'],99)[:2]))
        for j,m in enumerate(order):
            root=Path('group85/natural' if m in ['still','together'] else 'natural')
            b=(root/m/(k+'.png')).read_bytes()
            assert sha(b)==hashes[m][k][0]
            with Image.open(io.BytesIO(b)) as im:sheet.paste(im.resize((236,236),Image.Resampling.LANCZOS),(16+250*j,y+41))
    label(16,2346,'Exploratory sample  ·  Seed A, even indices  ·  Adaptations CC BY-SA 2.0  ·  Source credits in natural.zip',15)
    sheet.save('together.jpg',quality=88)
if __name__=='__main__':build()
