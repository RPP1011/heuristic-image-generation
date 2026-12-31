"""Post-hoc color-binding correction. Reuse an exported scene or inspect the matched layers."""
from draw import Portable
from glaze import RGB,cv,np,surface
from pigment import render,pigment
from plan import sha,read,save
from stream import encode
from pathlib import Path
import json,argparse

def repair(layer):
    # Keep the specific material. Also expose a leading color adjective.
    if 'material' not in layer or layer.get('tone'):return layer
    words=layer['word'].split()
    if len(words)>1 and words[0] in RGB:return dict(layer,tone=words[0])
    return layer

def corrected(p):
    q=dict(p,layers=[repair(l) for l in p['layers']],method75='bind')
    return encode(render(q,Portable(q)))

def nearest(pair):
    pic,m=pair[:2]
    center=np.median(pic[m>.8],axis=0)
    colors=['gray' if k=='grey' else k for k in RGB]
    values=[list(bytes.fromhex(RGB[k]))[::-1] for k in colors]
    lab=cv.cvtColor(np.array([[*values,center]],'f')/255,cv.COLOR_BGR2LAB)[0]
    return colors[np.argmin(np.linalg.norm(lab[:-1]-lab[-1],axis=1))]

def test():
    from PIL import Image,ImageDraw,ImageFont
    import io
    rows=[]
    for k,scene in read('natural_glaze').items():
        for i,q in enumerate(scene['layers']):
            if 'material' not in q:continue
            r=repair(q)
            if not r['tone']:continue
            rows.append(dict(key=k,layer=i,target=r['tone'].replace('grey','gray'),compound=q is not r,
                glaze=nearest(surface(q)),pigment=nearest(pigment(q)),bind=nearest(pigment(r))))
    save('colors',rows)
    sheet=Image.new('RGB',(1032,880),'#f6f4ed')
    draw=ImageDraw.Draw(sheet)
    for i,name in enumerate(['Glaze','Pigment','Compound fix']):
        draw.text((14+340*i,13),name,font=ImageFont.truetype('DejaVuSans-Bold.ttf',21),fill='#21403c')
    from draw import embed
    from glaze import Glaze
    e=Glaze()
    for j,i in enumerate([6,42]):
        t=read('natural')[i]
        p=embed(e,e.plan(t['text'],t['seeds'][0]))
        y=59+j*392
        draw.text((14,y),t['text'],font=ImageFont.truetype('DejaVuSans-Bold.ttf',18),fill='#21403c')
        for n,b in enumerate([encode(e.render(p)),encode(render(p,Portable(p))),corrected(p)]):
            im=Image.open(io.BytesIO(b))
            sheet.paste(im.resize((324,324),Image.Resampling.LANCZOS),(14+340*n,y+34))
    sheet.save('repair.jpg',quality=92)

def report():
    rows=read('colors');result={}
    for kind,data in [('all',rows),('compound',[q for q in rows if q['compound']])]:
        result[kind]=dict(n=len(data),**{m:sum(q[m]==q['target'] for q in data) for m in ('glaze','pigment','bind')})
    save('repair',result)
    print(result)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scene',type=Path,nargs='?')
    ap.add_argument('--out',type=Path,default=Path('corrected.png'))
    ap.add_argument('--report',action='store_true')
    a=ap.parse_args()
    if a.report:report()
    elif a.scene:
        if a.out.suffix!='.png':ap.error('Use a PNG output')
        a.out.write_bytes(corrected(json.loads(a.scene.read_text())))
    else:test();report()
