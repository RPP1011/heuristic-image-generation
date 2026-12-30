from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
methods=['native','whole','blind','annotated','predicted','reference']
from io import BytesIO
import tarfile

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    page=Image.new('RGB',(1052,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#1c3937')
    label(28,17,'Does transferring named parts preserve object structure?',28,True)
    label(28,66,'First seed   /   1024 × 1024 outputs   /   One-step SANA-Sprint reference',19)
    for j,s in enumerate(['Original views','Whole view','Predicted parts','SANA-Sprint']):
        label(28+252*j,107,s,19,True)
    indices=[0,5,13,19,52]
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
    colors=json.loads(Path('colors/prompts.json').read_text())
    page=Image.new('RGB',(1052,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    label(28,17,'Changing two colors with the seed held fixed',30,True)
    label(28,66,'Both systems receive the same text. First seed for the first five subjects.',18)
    for j,s in enumerate(['Predicted parts','Swapped colors','SANA-Sprint','Swapped colors']):
        label(28+252*j,107,s,19,True)
    for i in range(5):
        y=144+276*i
        label(28,y,colors[2*i]['text'],17)
        for j in range(4):
            m='predicted' if j<2 else 'reference'
            with Image.open(f'colors/out/{m}/{2*i+j%2:02d}-0.png') as im:
                page.paste(im.convert('RGB').resize((240,240),Image.Resampling.LANCZOS),(28+252*j,y+25))
    label(28,1535,'PACO-LVIS and COCO foreground adaptations · CC BY-SA 4.0 · Credit records in the viewer',15)
    page.save('colors.jpg',quality=90)
    # All three variants for all 48 color draws.
    with tarfile.open('colors.tar','w') as ar:
        for p in colors:
            for j in range(2):
                key=f"{p['index']:02d}-{j}"
                strip=Image.new('RGB',(3*256,256))
                for k,m in enumerate(['annotated','predicted','reference']):
                    with Image.open(f'colors/out/{m}/{key}.png') as im:
                        strip.paste(im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS),(256*k,0))
                data=BytesIO();strip.save(data,format='WEBP',quality=81)
                entry=tarfile.TarInfo(key+'.webp');entry.size=data.tell();data.seek(0);ar.addfile(entry,data)
if __name__=='__main__':main()
