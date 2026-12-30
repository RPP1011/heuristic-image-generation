from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
methods=['native','nearest','local','fixed','grammar','reference']
from io import BytesIO
import tarfile

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    page=Image.new('RGB',(1052,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#1c3937')
    label(28,17,'Can a new outline guide surface placement?',30,True)
    label(28,66,'First seed   /   1024 × 1024 outputs   /   One-step SANA-Sprint reference',19)
    for j,s in enumerate(['Original views','Nearest','Learned regions','SANA-Sprint']):
        label(28+252*j,107,s,19,True)
    indices=[0,5,13,19,43]
    with tarfile.open('strips.tar','w') as ar:
        for p in prompts:
            i=p['index']
            for j in range(2):
                key=f'{i:02d}-{j}'
                strip=Image.new('RGB',(6*256,256))
                for k,m in enumerate(methods):
                    with Image.open(f'out/{m}/{key}.png') as im:
                        assert im.size==(1024,1024)
                        pic=im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
                    strip.paste(pic,(256*k,0))
                    if j==0 and i in indices and k in (0,1,4,5):
                        y=144+276*indices.index(i)
                        if k==0:label(28,y,p['text'],17)
                        page.paste(pic.resize((240,240),Image.Resampling.LANCZOS),(28+252*(0,1,4,5).index(k),y+25))
                data=BytesIO()
                strip.save(data,format='WEBP',quality=81)
                entry=tarfile.TarInfo(key+'.webp')
                entry.size=data.tell()
                data.seek(0)
                ar.addfile(entry,data)
    label(28,1535,'COCO foreground adaptations · CC BY-SA 4.0 · Source records and all draws in the viewer',15)
    page.save('scenes.jpg',quality=88)
    page=Image.new('RGB',(1052,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    label(28,17,'Unseen outlines from 6 of 79 categories',32,True)
    label(28,66,'First validation mask    /    Identical outlines across columns    /    No target color input',18)
    for j,s in enumerate(['Color only','Nearest','Hand cost','Learned local','Learned joint']):
        label(28+201*j,109,s,18,True)
    names=sorted(json.loads(Path('views.json').read_text())['catalog'])
    for i,name in enumerate(['airplane','bicycle','cat','elephant','fire hydrant','pizza']):
        y=145+i*230
        label(28,y,name.capitalize(),17,True)
        for j,m in enumerate(['tone','nearest','fixed','local','grammar']):
            p=Path('isolated')/f'{names.index(name):02d}-0-{m}.png'
            with Image.open(p) as im:
                page.paste(im.convert('RGB').resize((193,193),Image.Resampling.LANCZOS),(28+201*j,y+24))
    label(28,1535,'Adaptations of COCO examples · CC BY-SA 4.0 · Credits in the offline viewer',15)
    page.save('objects.jpg',quality=92)
if __name__=='__main__':main()
