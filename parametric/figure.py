"""Render the same program with different controls, at a common scale."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from program import Pen

def render():
    e=json.loads(Path('examples.json').read_text())[0]
    pen=Pen()
    pic=Image.new('RGB',(2800,1090),'#f6f5ef')
    d=ImageDraw.Draw(pic)
    def label(x,y,text,size,bold=False,color='#193536',align='la'):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size*2)
        d.text((2*x,2*y),text,fill=color,font=font,anchor=align)
    label(42,22,'One learned operation, five programs',34,True)
    label(42,77,'The same foot stays fixed. Each orange disk advances the path. The teal shape starts at its endpoint.',20)
    variants=[('One step',1,0,1,55),('Two steps',2,0,1,55),('Three steps',3,0,1,55),
              ('Bend and taper',4,13,.91,55),('Attach another rule',3,0,1,dict(op=1,count=1,tail=2))]
    for i,(title,n,turn,taper,tail) in enumerate(variants):
        x=44+265*i
        d.rounded_rectangle((x*2,260,(x+250)*2,940),radius=30,fill='white')
        program=dict(op=e['op'],count=n,tail=tail,turn=turn,taper=taper)
        circles=list(pen.run(program,complex(e['x'],e['y'])))
        def disk(a,b,r,c):
            xx=2*(x+125+(a-33)*5.6)
            yy=2*(177+(b-10)*5.6)
            rr=r*11.2
            d.ellipse((xx-rr,yy-rr,xx+rr,yy+rr),fill=c)
        for a,b,r in e['other']:disk(a,b,r,'#21464d')
        for k,v in enumerate(circles):disk(*v,'#e96926' if k<n else '#178c86')
        label(x+125,446,title,19,True,align='mm')
    label(42,492,'The last two programs are custom edits. The original training grammar used one to three steps for this ending.',18)
    pic.resize((1400,545),Image.Resampling.LANCZOS).save('steps.png')
if __name__=='__main__':render()
