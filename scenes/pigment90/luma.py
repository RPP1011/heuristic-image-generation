"""Post hoc test on completed renders. Restore neutral brightness before scoring."""
from plan import read,save,sha
import numpy as np,cv2 as cv,sys
from pathlib import Path
cv.setNumThreads(1)
def restore(base,edited):
    # Preserve Y' (BT.601 coefficients on gamma-coded channels), scaling chroma to fit.
    y=lambda im:cv.cvtColor(im.astype('f'),cv.COLOR_BGR2GRAY)[:,:,None]
    original=y(base)
    chroma=edited-y(edited)
    gain=np.minimum(1,np.minimum((255-original)/np.maximum(.001,chroma.max(2,keepdims=True)),
                                 original/np.maximum(.001,-chroma.min(2,keepdims=True))))
    out=np.rint(original+gain*chroma).clip(0,255).astype('uint8')
    assert np.max(abs(y(out)-original))<.51
    return out

def build():
    from draw import encode
    h=read('confirm_hashes')
    save('repaint',read('confirm'))
    out={}
    for m in ['fixed','pigment']:
        d=Path('repaint',m);d.mkdir(exist_ok=True,parents=True)
        out[m]={}
        for k in sorted(h[m]):
            def image(name):
                b=Path('confirm',name,k+'.png').read_bytes()
                assert sha(b)==h[name][k][0]
                return cv.imdecode(np.frombuffer(b,np.uint8),1)
            pic=restore(image('neutral'),image(m))
            b=encode(pic)
            (d/(k+'.png')).write_bytes(b)
            out[m][k]=[sha(b),0]
        print(m,len(out[m]),flush=True)
    save('repaint_hashes',out)

def score():
    from intervene import predicted,color
    boxes=read('repaint_boxes');h=read('repaint_hashes')
    out={}
    for m in h:
        for k,(digest,_) in h[m].items():
            key=m+'/'+k
            b=Path('repaint',key+'.png').read_bytes()
            assert sha(b)==digest
            pic=cv.imdecode(np.frombuffer(b,np.uint8),1)
            out[key]={c:predicted(color(pic,box)) if conf>=.5 else None for c,(conf,box) in boxes[key].items()}
    save('repaint_colors',out)

def report():
    from report import interval
    base=read('confirm_boxes');edits=read('repaint_boxes')
    cols=read('repaint_colors')
    ps=read('confirm')
    rows=read('intervention_rows')
    out={}
    for m in ('pigment','fixed'):
        grades={}
        for r in rows:
            if r['group']!='controlled' or r['method']!=m:continue
            for z,ds in enumerate(r['det']):
                grades[f"{r['id']*3+z:02d}-{r['seed']}"]=[e['match'] for e in ds]
        assert len(grades)==144
        before=[];after=[];neutral=[];old=[];new=[];ids=[]
        for k in sorted(grades):
            p=ps[int(k[:2])]
            ids.append(p['pair_id'])
            key=m+'/'+k
            before.append([base[key][c][0] for c in p['pair']])
            after.append([edits[key][c][0] for c in p['pair']])
            neutral.append([base['neutral/'+k][c][0] for c in p['pair']])
            old.append(all(grades[k]))
            new.append(all(cols[key][c]==w for c,w in zip(p['pair'],p['colors'])))
        a=out[m]=dict(correct_before=sum(old),correct_after=sum(new),
                      change=interval(np.subtract(np.array(new,float),old),np.array(ids)))
        for threshold in [.25,.5,.75]:
            n,b,e=[np.array(x)>=threshold for x in (neutral,before,after)]
            a[str(threshold)]=dict(neutral=int(n.sum()),before=int(b.sum()),after=int(e.sum()),
                lost_from_neutral=int((n&~b).sum()),added_from_neutral=int((b&~n).sum()),
                both_before=int(b.all(1).sum()),both_after=int(e.all(1).sum()),
                change=interval(e.mean(1)-b.mean(1),np.array(ids)))
        print(m,a['0.5'],sum(old),sum(new))
    save('luma',out)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    else:
        if '--report' not in sys.argv:score()
        report()
