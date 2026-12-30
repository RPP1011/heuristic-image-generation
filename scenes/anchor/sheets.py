from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
methods=['gather','site','shadow','light','anchor','reference']
from io import BytesIO
import tarfile

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    page=Image.new('RGB',(1562,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#1c3937')
    label(28,17,'Lighting and placement    /    PartiPrompts and COCO',28,True)
    label(28,66,'First seed   /   1024 × 1024 outputs   /   One-step SANA-Sprint reference',19)
    for j,s in enumerate(['Gather','Placement','Shadow','Light','Anchor','SANA-Sprint']):
        label(28+252*j,107,s,19,True)
    indices=[4,8,48,49,50]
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
                    if j==0 and i in indices:
                        y=144+276*indices.index(i)
                        if k==0:label(28,y,p['text'][:152]+('…' if len(p['text'])>152 else ''),min(16,2100//min(152,len(p['text']))))
                        page.paste(pic.resize((240,240),Image.Resampling.LANCZOS),(28+252*k,y+25))
                data=BytesIO()
                strip.save(data,format='WEBP',quality=81)
                entry=tarfile.TarInfo(key+'.webp')
                entry.size=data.tell()
                data.seek(0)
                ar.addfile(entry,data)
    label(28,1535,'COCO and Quick, Draw! annotations · CC BY 4.0   /   Photo adaptations · CC BY 2.0   /   Credits in viewer',15)
    page.save('scenes.jpg',quality=86)
if __name__=='__main__':main()
