"""Visualize the closest pair from the Joint duplicate audit."""
from plan import read,sha
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
out=Image.new('RGB',(1050,825),'#f5f2ea')
draw=ImageDraw.Draw(out)
def text(x,y,value,size):
    draw.text((x,y),value,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#203835')
for i,name in enumerate(('Joint','Fresco','SANA-Sprint')):
    text(20+i*342,12,name,22)
for row,item in enumerate(read('repeat')['joint']['closest_pair']):
    g,k=item.split('/')
    v=read(g+'_joint')[k]
    p=read('holdout' if g=='fresh' else 'natural')[int(k[:2])]
    y=55+row*380
    text(20,y,p['text']+'   /   '+item+'   /   '+str(len(v['layers']))+' foreground layers   /   '+v['setting'],17)
    for i,m in enumerate(('joint','fresco','reference')):
        path=Path(g,m,k+'.png')
        assert sha(path.read_bytes())==read(g+'_hashes')[m][k][0]
        with Image.open(path) as im:
            out.paste(im.resize((326,326),Image.Resampling.LANCZOS),(20+i*342,y+35))
out.save('failure.jpg',quality=91)
