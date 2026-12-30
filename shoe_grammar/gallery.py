"""Show each validation-selected motif in the first five eligible held-out shoes."""
from audit import run
from evaluate import render
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def font(n,bold=False):
    return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
def draw():
    db,test,rules,stats=run()
    masks=np.unpackbits(db['bits'],axis=2).astype(bool)
    ink='#14293c'
    note='#485c6c'
    canvas=Image.new('RGB',(1260,1150),'#f5f5f0')
    d=ImageDraw.Draw(canvas)
    d.text((44,30),'Which shapes recur in new shoes?',font=font(39,True),fill=ink)
    d.text((46,90),'Orange shows one learned rule in five different products. Gray shows the rest of the outline.',font=font(21),fill=note)
    for j,s in enumerate(stats):
        y=152+159*j
        d.line((46,y-10,1214,y-10),fill='#c9d0ce',width=1)
        d.text((46,y+16),s['category'],font=font(26,True),fill=ink)
        d.text((46,y+55),'Rule %03d'%s['rule'],font=font(20,True),fill='#b8420b')
        d.text((46,y+89),'%.0f%% here  /  %.0f%% elsewhere'%(100*s['support']/s['total'],100*s['others']/s['other_total']),font=font(18),fill=note)
        for k,idx in enumerate(s['examples']):
            rgb=np.full((64,64,3),255,np.uint8)
            rgb[masks[idx]]=[161,177,187]
            rgb[render(test[s['rule']][idx])]=[230,84,28]
            im=Image.fromarray(rgb).resize((136,136),Image.Resampling.NEAREST)
            canvas.paste(im,(360+178*k,y))
    d.text((46,1110),'Rules were chosen on validation products. Frequencies use a different test split.',font=font(18),fill=note)
    canvas.save('discoveries.png')

if __name__=='__main__':draw()
