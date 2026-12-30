from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
methods=['photo','nearest','mean','strips','quilt','foreign','average','scale','reference']
from io import BytesIO
import tarfile

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    page=Image.new('RGB',(1052,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#1c3937')
    label(28,17,'Can three photographs fill one outline?',30,True)
    label(28,66,'First seed   /   1024 × 1024 outputs   /   One-step SANA-Sprint reference',19)
    for j,s in enumerate(['Original texture','Three-way seams','Scale blend','SANA-Sprint']):
        label(28+252*j,107,s,19,True)
    indices=[0,4,7,12,42]
    with tarfile.open('strips.tar','w') as ar:
        for p in prompts:
            i=p['index']
            for j in range(2):
                key=f'{i:02d}-{j}'
                strip=Image.new('RGB',(9*256,256))
                for k,m in enumerate(methods):
                    with Image.open(f'out/{m}/{key}.png') as im:
                        assert im.size==(1024,1024)
                        pic=im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
                    strip.paste(pic,(256*k,0))
                    if j==0 and i in indices and k in (0,5,7,8):
                        y=144+276*indices.index(i)
                        if k==0:label(28,y,p['text'],17)
                        page.paste(pic.resize((240,240),Image.Resampling.LANCZOS),(28+252*(0,5,7,8).index(k),y+25))
                data=BytesIO()
                strip.save(data,format='WEBP',quality=81)
                entry=tarfile.TarInfo(key+'.webp')
                entry.size=data.tell()
                data.seek(0)
                ar.addfile(entry,data)
    label(28,1535,'COCO foreground adaptations · CC BY-SA 4.0 · Source records and all draws in the viewer',15)
    page.save('quilt_examples.jpg',quality=88)
if __name__=='__main__':main()
