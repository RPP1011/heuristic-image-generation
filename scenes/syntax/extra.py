"""Small uncurated visual audits. Full-resolution hashes and ranks are separate."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def create(path,n,columns,rows):
    w,h=230,280
    canvas=Image.new('RGB',(2*(len(columns)*w+42),82+((n+1)//2)*h),'#fbf9f0')
    d=ImageDraw.Draw(canvas)
    for i,(label,files) in enumerate(rows):
        x=21+(i%2)*(len(columns)*w+42)
        y=80+(i//2)*h
        if i<2:
            for j,name in enumerate(columns):
                d.text((x+j*w,20),name,font=ImageFont.truetype(FONT,22),fill='#244540')
        d.text((x,y),label,font=ImageFont.truetype(FONT,18),fill='#753e28')
        for j,file in enumerate(files):
            with Image.open(file) as im:
                pic=im.convert('RGB').resize((221,221),Image.Resampling.LANCZOS)
                canvas.paste(pic,(x+j*w,y+32))
    canvas.save(path,quality=83)

def main():
    broad=json.loads(Path('broad/prompts.json').read_text())
    rows=[]
    for p in broad[::4]:
        rows.append((p['group']+'  /  PartiPrompts row '+str(p['row']),
            [Path('broad/out')/m/f"{p['index']:02d}-0.png" for m in ['scene','compose','reference']]))
    create('broad.jpg',12,['Previous','Composed','SANA-Sprint'],rows)

    before=json.loads(Path('broad.json').read_text())
    x,y,z=[sorted([r for r in before if r['method']==m],key=lambda r:r['key']) for m in ('scene','compose','reference')]
    print('changed images',sum(a['sha']!=b['sha'] for a,b in zip(x,y)))
    assert len(x)==len(y)==len(z)==96 and all(a['row']==b['row']==c['row'] and a['seed']==b['seed']==c['seed'] for a,b,c in zip(x,y,z))
if __name__=='__main__':main()
