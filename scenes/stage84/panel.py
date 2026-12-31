"""Show a systematic first-seed sample of the post hoc mixer interventions."""
from pathlib import Path
import io
from plan import read,sha
from PIL import Image,ImageDraw,ImageFont
from textwrap import wrap
def build():
    sheet=Image.new('RGB',(1260,2398),'#f7f5ee')
    def label(x,y,t,s=17):
        ImageDraw.Draw(sheet).multiline_text((x,y),t,spacing=2,fill='#143734',font=ImageFont.truetype('DejaVuSans-Bold.ttf',s))
    order=['ground','backdrop','solo','anchor','wash']
    for j,name in enumerate(order):label(12+250*j,6,name.title(),22)
    hashes={**read('fresh_hashes'),**read('split_hashes')}
    for row,q in enumerate(read('holdout')[::12]):
        y=44+290*row;k=f"{q['index']:02d}-0"
        label(12,y,'\n'.join(wrap(k+'   '+q['text'],114)[:2]))
        for j,m in enumerate(order):
            root=Path('fresh' if j<2 else 'split/fresh')
            b=(root/m/(k+'.png')).read_bytes()
            assert sha(b)==hashes[m][k][0]
            with Image.open(io.BytesIO(b)) as im:
                sheet.paste(im.resize((236,236),Image.Resampling.LANCZOS),(12+250*j,y+44))
    label(12,2365,'Exploratory comparison   /   Every twelfth broad prompt, seed A   /   Adaptations CC BY-SA 2.0   /   Credits in fresh.zip',15)
    sheet.save('mix.jpg',quality=86)
if __name__=='__main__':build()
