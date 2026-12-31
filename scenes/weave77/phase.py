"""Post-hoc texture transfer using the phase of large features from one source."""
import numpy as np
from weave import registered,Weave,blur,gray,raw,extend,paths,cv,N
from pathlib import Path
from plan import read,save,sha
from stream import encode
import time,sys,json
def transfer(tiles,mask,prior):
    # Keep edges of the caption-ranked texture. Vary their amplitude with
    # cross-source local energy, and borrow fine texture on quieter surfaces.
    if len(tiles)<2:return tiles[0]
    weights=.08+prior
    weights/=weights.sum(0)
    medium=np.stack([blur(t,2.5) for t in tiles])
    coarse=np.stack([blur(t,12) for t in tiles])
    smooth=np.stack([blur(t,28) for t in tiles])
    base=(smooth*weights[:,:,:,None]).sum(0)
    output=.32*smooth[0]+.68*base
    for j,band in enumerate((coarse-smooth,medium-coarse,tiles-medium)):
        y=np.stack([gray(t) for t in band])
        power=np.stack([blur(t*t,[13.,7.,3.][j]) for t in y])
        average=(power*weights).sum(0)
        gain=np.clip(np.sqrt((average+36)/(power[0]+36)),.68,1.42)
        out=band[0]*(.3+.7*gain[:,:,None])
        if j==2:
            # Preserve dominant fine edges, transfer high frequencies into low-contrast areas.
            k=np.argmax(prior[1:]+.15*np.log1p(power[1:]),axis=0)+1
            donated=np.take_along_axis(band,k[None,:,:,None],0)[0]
            share=np.clip(42/(power[0]+48),.08,.72)[:,:,None]
            out=out*np.sqrt(1-share*share)+share*donated
        output+=out
    return output.clip(0,255).astype('f')
def sourcebank(lib):
    ids=sorted({int(k) for vv in lib.db.values() for v in vv for k in v['samples']})
    def descriptor(z,m):
        d=cv.resize(gray(extend(z,m)),(24,24),interpolation=cv.INTER_AREA).ravel()
        d-=d.mean()
        return d/max(.001,np.linalg.norm(d))
    bank=np.stack([descriptor(raw(lib,k),paths(lib.get(k)['outline'])>0) for k in ids])
    bank=np.vstack([bank,bank.reshape(-1,24,24)[:,:,::-1].reshape(len(ids),-1)])
    def nearest(z,m):
        sim=np.maximum(*np.split(bank@descriptor(z,m),2))
        return [ids[int(sim.argmax())],round(float(sim.max()),6)]
    return nearest

class Phase(Weave):
    def __init__(self,audit=False):
        super().__init__('weave')
        self.lookup=sourcebank(self.lib) if audit else None
    def render(self,p):
        # Use the unmodified archived rasterizer with a scoped surface callback.
        import weave
        before=weave.form
        def phase(lib,q):
            tiles,mask,r=registered(lib,q)
            z=transfer(tiles,mask,r)
            if self.lookup:q['nearest']=self.lookup(z,mask)
            return z,mask,q['fusion']['shape']
        try:
            weave.form=phase
            return super().render(p)
        finally:weave.form=before
def trial(g):
    e=Phase(True)
    ps=read('natural' if g=='natural' else 'holdout')
    logs=read(g+'_weave')
    out=Path('follow',g,'phase');out.mkdir(parents=True,exist_ok=True)
    rows={}
    for i,q in enumerate(ps):
        for j,seed in enumerate(q['seeds']):
            k=f'{i:02d}-{j}'
            start=time.perf_counter()
            p=e.plan(q['text'],seed);b=encode(e.render(p))
            (out/(k+'.png')).write_bytes(b)
            ms=1000*(time.perf_counter()-start)
            assert seed==logs[k]['seed'] and b[16:24]==(1024).to_bytes(4,'big')*2
            assert len(p['layers'])==len(logs[k]['layers'])
            for cur,old in zip(p['layers'],logs[k]['layers']):
                if 'figure' in cur:assert json.loads(json.dumps(cur['figure']))==old['figure']
                else:assert cur['alpha71']==old['alpha'] and cur['quilt']==old['quilt']
            near=[v.get('nearest') for v in p['layers']]
            if not any(near):assert sha(b)==logs[k]['sha']
            rows[k]=dict(sha=sha(b),seed=seed,ms=round(ms,3),nearest=near)
    save('phase_'+g,rows)
    save('follow/'+g+'_hashes',dict(phase={k:[v['sha'],0] for k,v in rows.items()}))
    print('PHASE',g,len(rows))
if __name__=='__main__':
    if sys.argv[1] in ('fresh','natural'):trial(sys.argv[1])
    else:
        e=Phase()
        text=sys.argv[1];seed=int(sys.argv[2])
        p=e.plan(text,seed);b=encode(e.render(p));Path('phase.png').write_bytes(b)
        p['method77']='phase'
        save('phase_scene',p);print(sha(b))
