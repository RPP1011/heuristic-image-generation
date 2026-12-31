"""Combine two independent, foreground-masked context images under a fixed drawing program."""
from stencil import *
from plan import Index
from contextlib import contextmanager
import warp as body_module
import scenery

class Places:
    def __init__(self):
        self.z=zipfile.ZipFile('places.zip')
        self.index=Index(json.loads(self.z.read('captions.json')))
    @lru_cache(32)
    def load(self,i):
        def get(ext,flag):
            return cv.imdecode(np.frombuffer(self.z.read(str(i)+ext),np.uint8),flag).astype('f')
        return get('.webp',cv.IMREAD_COLOR),get('.png',cv.IMREAD_GRAYSCALE)
    def plan(self,p):
        blocked={i for a in p['layers'] for i in a.get('images',[])}
        blocked.update(a.get(key) for key in ['geometry','source'] for a in p['layers'])
        pool=[r for r in self.index.rank(p['text']) if r['image'] not in blocked]
        if len(pool)<2:
            used={r['image'] for r in pool}
            pool.extend(dict(image=i,score=0.,matches=[]) for i in sorted(self.index.rows)[:48] if i not in blocked|used)
        rng=np.random.default_rng(p['seed']+23491)
        def merit(r):
            return r['score']/max(pool[0]['score'],.1)-.25*self.index.rows[r['image']]['missing']+.073*rng.gumbel()
        pair=sorted(pool,key=merit,reverse=True)[:2]
        p['context']=dict(images=[x['image'] for x in pair],matches=[x['matches'] for x in pair],flip=bool(rng.integers(2)))

    def backdrop(self,p):
        c=p['context'];(a,m),(b,n)=map(self.load,c['images'])
        if c['flip']:b=b[:,::-1];n=n[:,::-1]
        # Choose a low-error horizontal or vertical seam. Penalize visible inpainted areas.
        a=a+.28*(b.mean((0,1))-a.mean((0,1)))
        b=b+.28*(a.mean((0,1))-b.mean((0,1)))
        y,x=np.indices(m.shape,dtype='f')
        error=np.abs(a-b).mean(2)/80.
        candidates=[]
        for axis in (0,1):
            overlap=np.cumsum(m-n,axis=axis)/160
            cost=error+4.*overlap+5*((y if axis==0 else x)/160-.5)**2
            cost=cost.T if axis==0 else cost
            cost[:,:45]=cost[:,115:]=1000
            _,line=path(cost)
            u=(line[None,:]-y) if axis==0 else (line[:,None]-x)
            w=blur((u>0).astype('f'),5.)
            score=float((w*m+(1-w)*n).mean()+.16*error[np.abs(u)<3].mean())
            candidates.append((score,axis,line,w))
        score,axis,line,w=min(candidates,key=lambda c:c[0])
        c.update(axis=axis,line=line.tolist(),share=round(float(w.mean()),5),
                 inpaint=round(float((m*w+n*(1-w)).mean()),5))
        w=w[:,:,None]
        raw=rgbbyte(a*w+b*(1-w))
        return cv.resize(raw,(1024,1024),interpolation=cv.INTER_CUBIC)

@contextmanager
def replace_background(canvas):
    # Both inherited paths use the same callback. All other foreground operations stay fixed.
    old_paint,old_background=scenery.paint,body_module.background
    def inject(plan):
        return canvas.copy(),(48,44,40)
    try:
        scenery.paint=body_module.background=inject
        yield
    finally:
        scenery.paint,body_module.background=old_paint,old_background

def draw(places,atlas,W,p,empty=False):
    if 'context' not in p:places.plan(p)
    canvas=places.backdrop(p)
    if empty:return finish(canvas,p['seed'])
    with replace_background(canvas):
        return scene_image(atlas,W,p)
