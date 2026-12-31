"""Exploratory comparator. Apply the same rank transport once to the whole silhouette."""
from parts import *
from plan import read,save,sha
from time import perf_counter
import sys,resource

def whole(lib,p,collect=False):
    a,b=p['donors']
    g=region(lib,a);h=region(lib,b)
    y=artwork(lib,b,p['ink'])
    if p['reflect']:h=h[:,::-1];y=y[:,::-1]
    target,origin=transport(g>=0,h>=0)
    x=np.zeros_like(y)
    x[target]=y[origin]
    if collect:return x
    # Copy the nearest visible cell into transparent padding before interpolation.
    _,labels=cv.distanceTransformWithLabels((g<0).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    x=x[g>=0][labels-1]
    field=distance(g>=0)
    rng=np.random.default_rng(p['grain_seed'])
    fine,mid=np.sqrt((np.square(lib.get(a)['rms'])+np.square(lib.get(b)['rms']))*.5)
    grit=noise(rng)*min(12,fine*.72)
    soft=resize(rng.standard_normal((36,36),dtype=np.float32),N)
    fluct=grit+soft*min(5.,mid*.18)
    raw=x+(p['light']*relief(field)+p['grain']*fluct)[:,:,None]
    p['ratio']=float(np.exp(np.log(p['source_ratios'][0])))
    return np.clip(raw,0,255).astype('f'),(g>=0).astype('f')

def paint_whole(lib,p,method):
    raw,mask=whole(lib,p)
    if p.get('tone'):
        hue=color(COLORS[p['tone']])
        light=gray(raw)
        val=(light-np.mean(light[mask>.5]))[:,:,None]
        raw=.25*raw+.75*np.clip(hue+val*.95,0,255)
    size=1024*p['extent']
    r=np.clip(p['ratio'],.09,11.)
    w=max(10,int(size*min(1,r)));h=max(10,int(size*min(1,1/r)))
    if p['mirror']:raw=raw[:,::-1];mask=mask[:,::-1]
    margin=int(.13*size)+4
    data=cv.copyMakeBorder(cv.resize(rgbbyte(raw),(w,h),interpolation=cv.INTER_CUBIC),margin,margin,margin,margin,cv.BORDER_REPLICATE)
    matte=cv.copyMakeBorder(cv.resize(mask,(w,h)),margin,margin,margin,margin,cv.BORDER_CONSTANT)
    H,W=matte.shape
    matrix=cv.getRotationMatrix2D((W/2,H/2),p['turn'],1)
    return cv.warpAffine(data,matrix,(W,H)),cv.warpAffine(matte,matrix,(W,H))


class Whole(Painter):
    def __init__(self):
        super().__init__('all')
        self.method='whole'
    def render(self,p):
        return render(None,p,p['policy'],paint_object=lambda db,q,ink,style:paint_whole(self.lib,q,style))

def main():
    e=Whole()
    d=Path('comparison');d.mkdir(exist_ok=True)
    for f in ['fresh','focus','natural','holdout.json','focus.json','natural.json','fresh_targets.json']:
        if not (d/f).is_symlink():(d/f).symlink_to('../'+f)
    for g in ['fresh','focus','natural']:
        dest=Path(g,'whole');dest.mkdir(parents=True,exist_ok=True)
        orig=read(g+'_learned_all')
        rows={};H={}
        for i,q in enumerate(read('holdout' if g=='fresh' else g)):
            for j,s in enumerate(q['seeds']):
                k=f'{i:02d}-{j}'
                t=perf_counter()
                plan=e.plan(q['text'],s)
                data=encode(e.render(plan))
                (dest/(k+'.png')).write_bytes(data)
                ms=(perf_counter()-t)*1000
                r=orig[k]
                assert r['seed']==s and len(r['layers'])==len(plan['layers'])
                for old,new in zip(r['layers'],plan['layers']):
                    assert all(old[f]==new[f] for f in old)
                assert data[16:24]==(1024).to_bytes(4,'big')*2
                rows[k]=dict(sha=sha(data),seed=s,ms=round(ms,3),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,layers=r['layers'])
                H[k]=[sha(data),0]
        save(g+'_whole',rows)
        save('comparison/'+g+'_hashes',dict(whole=H))
        print(g,len(H),'WHOLE',flush=True)
if __name__=='__main__':main()