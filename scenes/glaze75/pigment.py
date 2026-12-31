"""Follow-up. Enforce the named color on the final material while retaining tonal detail."""
from glaze import *
from plan import read,save,sha
from stream import encode
import sys,os
def pigment(q):
    if not q['tone']:return surface(q)
    pic,m,x,y=surface(dict(q,tone=None))
    bgr=np.array(list(bytes.fromhex(RGB[q['tone']]))[::-1],'f')
    lum=cv.cvtColor(pic,cv.COLOR_BGR2GRAY)
    inside=m>.8
    lo,mid,hi=np.percentile(lum[inside],[3,50,97])
    # Use asymmetric headroom for very dark/light pigments. Preserve strongly
    # contrasting details (eyes, outlines and specular reflections).
    v=lum-mid
    target=float(bgr@np.array([.114,.587,.299]))
    light=np.clip((253-target)/110,.24,1.05)
    dark=np.clip(target/100,.25,1.05)
    tone=bgr+(np.maximum(v,0)*light+np.minimum(v,0)*dark)[:,:,None]
    residual=(pic-lum[:,:,None])*.06
    accent=np.clip((abs(v)-65)/70,0,.78)[:,:,None]
    ink=(tone+residual)*(1-accent)+pic*accent
    return np.clip(ink,0,255),m,x,y

def render(p,lib):
    if not p.get('active'):return draw(lib,p)
    bg,ink=paint(p)
    for q in p['layers']:
        if 'material' in q:
            pic,m,x,y=pigment(q)
            q['alpha71']=hashlib.sha256(m.tobytes()).hexdigest()
        else:pic,m,x,y=prop_layer(lib,q)
        h,w=m.shape
        shadow=bg.copy()
        cv.ellipse(shadow,(round(x+w/2),y+h+6),(max(6,round(w*.42)),max(3,round(h*.037))),0,0,360,ink,-1,cv.LINE_AA)
        bg=cv.addWeighted(shadow,.21,bg,.79,0)
        layer(bg,pic,m,x,y)
    return finish(bg,p['seed'])


def trial(group):
    e=Glaze()
    data=read(group)
    d=Path('study',group);d.mkdir(exist_ok=True,parents=True)
    for path in [group+'.json','aesthetic.pth']:
        dest=d/('natural.json' if path.endswith('.json') else path)
        if not dest.is_symlink():dest.symlink_to(os.path.relpath(path,d))
    hashes={}
    for m in ['glaze','pigment']:
        q=d/'natural'/m
        q.mkdir(exist_ok=True,parents=True)
        hashes[m]={}
    ctrl=read('natural_glaze') if group=='natural' else None
    for i,t in enumerate(data):
        for j,seed in enumerate(t['seeds']):
            k=f'{i:02d}-{j}'
            p=e.plan(t['text'],seed)
            for m in hashes:
                if ctrl and m=='glaze':
                    b=Path('natural',m,k+'.png').read_bytes()
                    assert sha(b)==ctrl[k]['sha']
                else:b=encode(e.render(p) if m=='glaze' else render(p,e.lib))
                (d/'natural'/m/(k+'.png')).write_bytes(b)
                hashes[m][k]=[sha(b),0]
    save(str(d/'natural_hashes'),hashes)
    print(group,len(data),'RENDERED',flush=True)
if __name__=='__main__':trial(sys.argv[1])
