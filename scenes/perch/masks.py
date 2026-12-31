"""Replay the actual canvas transforms and measure painted alpha independently of the solver."""
import sys,tempfile
from render import *
import numpy as np
from relations import SUPPORT

TAP="""{
  const layer=document.createElement('canvas');layer.width=layer.height=1024;
  const ctx=layer.getContext('2d');
  ctx.setTransform(g.getTransform());ctx.drawImage(a.layer,-w/2,-w/2,w,w);
  window.captured[i]=layer;
}"""
def measure(top,base):
    # Columns where both have foreground. Compare facing edges within each column.
    first=1023-np.argmax(top[::-1],axis=0)
    last=np.argmax(base,axis=0)
    both=top.any(0)&base.any(0)
    gaps=last[both]-first[both]-1
    width=min(top.any(0).sum(),base.any(0).sum())
    together=int(((gaps<=3)&(gaps>=-3)).sum())
    occlusion=int((top&base).sum())
    return dict(gap=int(gaps.min()) if len(gaps) else None,
        direction=bool(np.nonzero(top)[0].mean()<np.nonzero(base)[0].mean()),
        coverage=round(float((gaps<=3).sum()/width),5),
        contact=bool(together or occlusion),overlap=round(float(occlusion/base.sum()),5))

def replay():
    html=Path('perch.html').read_text()
    marker='g.drawImage(a.layer,-w/2,-w/2,w,w);g.restore();'
    assert html.count(marker)==1
    html=html.replace(marker,TAP+marker).replace('image=engine.draw(plan);','window.captured=[];image=engine.draw(plan);')
    out={}
    with tempfile.TemporaryDirectory() as d,browser() as page:
        f=Path(d,'instrument.html')
        f.write_text(html)
        page.goto(f.as_uri())
        for group in ['paired','natural']:
            out[group]={}
            h=read(group+'_hashes.json')
            rows=read('pairs.json' if group=='paired' else 'natural.json')
            for p in rows:
                i=p['index']
                if group=='paired' and p['relation']!='on':continue
                if group=='natural' and (i not in SUPPORT or not h['perch'][f'{i:02d}-0'][1]):continue
                for j,seed in enumerate(p['seeds']):
                    k=f'{i:02d}-{j}'
                    for m in h:
                        if m=='reference':continue
                        png,r,_=draw(page,p['text'],seed,m)
                        assert sha(png)==h[m][k][0]
                        layers=page.evaluate("""()=>window.captured.map(c=>c.toDataURL().split(',')[1])""")
                        assert len(layers)==2
                        masks=[]
                        for v in layers:
                            import io
                            from PIL import Image
                            with Image.open(io.BytesIO(base64.b64decode(v))) as im:
                                masks.append(np.array(im.getchannel('A'))>=90)
                        names=[o['category'] for o in r['plan']['objects']]
                        if group=='paired':assert names==[p['first'],p['second']],(k,names)
                        out[group][m+'/'+k]=measure(*masks)
            print(group,len(out[group]),flush=True)
    write('masks.json',out)
def report():
    for group,rows in read('masks.json').items():
        for m in sorted(set(k.split('/')[0] for k in rows)):
            data=[v for k,v in rows.items() if k.startswith(m+'/')]
            # Operational success requires vertical order, some contact, and a visible support.
            eligible=[r for r in data if r['direction'] and r['contact'] and r['overlap']<.5]
            print(group,m,len(eligible),'/',len(data),'wide',sum(r['coverage']>=.1 for r in eligible),
                  'median overlap',np.median([r['overlap'] for r in data]))
if __name__=='__main__':
    if '--measure' in sys.argv:replay()
    report()
