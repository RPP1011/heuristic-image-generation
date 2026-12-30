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
            [Path('broad/out')/m/f"{p['index']:02d}-0.png" for m in ['snap','scene','reference']]))
    create('broad.jpg',12,['Previous contact','Scene','SANA-Sprint'],rows)
    rows=[]
    for r in json.loads(Path('isolated.json').read_text()):
        if r['name'] in ('tennis racquet','baseball bat','bench','skateboard','bicycle','umbrella') or r['i'] in range(10,345,60):
            label=f"{r['name']}   /   ranks {r['flat']['rank']} and {r['detail']['rank']}"
            rows.append((label,[Path('isolated')/f"{r['i']}-{m}.png" for m in ['flat','detail']]))
    create('parts.jpg',len(rows),['Outer shape','Interior lines'],rows)
if __name__=='__main__':main()
