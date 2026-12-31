"""Transfer the tonal layers and ink of an independently chosen vector part."""
from etch import Etcher,Pen,ink
from relief import *
from cut import partition,assign,predict
from pathlib import Path

ARMS=('intact','blank','matched','wrong','all','scrambled','learned','learned_all')
class Bank(Pen):
    def __init__(self):
        super().__init__()
        with zipfile.ZipFile('parts.zip') as z:d=json.loads(z.read('parts.json'))
        self.scale=np.array(d['scale'])
        self.shapes=d['rows']
    def recipe(self,k):return self.shapes[str(k)]

def flipped(desc):
    a=desc.copy()
    a[:,0]=1-a[:,0]
    a[:,6:]=a[:,6:].reshape(-1,3,3)[:,:,::-1].reshape(-1,9)
    return a

@lru_cache(1)
def weights():return np.array(json.loads(Path('weights.json').read_text())['weights'])

def choose(lib,p):
    a,b=p['donors']
    u,v=[np.array(lib.recipe(i)['features']) for i in (a,b)]
    if p['reflect']:v=flipped(v)
    perm,cost=assign(u,v,lib.scale)
    rng=np.random.default_rng(p['grain_seed']+19001)
    # All 9 derangements are eligible. No access to appearance or evaluators.
    from cut import PERMS
    deranged=PERMS[(PERMS!=np.arange(4)).all(axis=1)]
    wrong=np.array(perm)[deranged[int(rng.integers(len(deranged)))]].tolist()
    j=int(rng.integers(4))
    p.update(learned=predict(u,v,lib.scale,weights()),match=perm,wrong=wrong,part=j,cost=cost,area=float(u[j,2]),ink=1.)

def assignment(p,m):
    # -1 means keep the target, -2 means discard its markings and use plain pigment.
    if m=='custom':return p['take']
    if m=='intact':return [-1]*4
    slots=p['wrong'] if m in ('wrong','scrambled') else p['match']
    if m in ('learned','learned_all'):slots=p['learned']
    if m in ('all','scrambled','learned_all'):return list(slots)
    return [(-2 if m=='blank' else slots[j]) if j==p['part'] else -1 for j in range(4)]

def region(lib,k):
    rec=lib.recipe(k)
    m=paths(lib.get(k)['outline'])
    return partition(m,rec['cuts'])[0]

def transport(target,donor):
    # Expression in intrinsic area coordinates. Map rows by cumulative mass and
    # map x by its rank among the occupied cells of that row, excluding holes.
    y,x=np.nonzero(target)
    dy,dx=np.nonzero(donor)
    assert len(y) and len(dy)
    a=np.bincount(y,minlength=N)
    b=np.bincount(dy,minlength=N)
    start=a.cumsum()-a
    q=(start[y]+.5*a[y])/len(y)
    row=dy[np.minimum((q*len(dy)).astype('i'),len(dy)-1)]
    pos=(np.arange(len(x))-start[y]+.5)/a[y]
    i=(b.cumsum()-b)[row]+np.minimum((pos*b[row]).astype('i'),b[row]-1)
    return (y,x),(row,dx[i])

def artwork(lib,key,strength=1.):
    v=lib.get(key)
    level=np.stack([paths(b) for b in v['marks']]).sum(axis=0)
    base=blur(np.array(v['palette'],'f')[level],.84)
    return base+strength*ink(lib.strokes(key))[:,:,None]

def compose(lib,p,m,collect=False):
    a,b=p['donors']
    g=region(lib,a);h=region(lib,b)
    take=assignment(p,m)
    if p['reflect']:h=h[:,::-1]
    assert len(take)==4 and all(i in (-2,-1,0,1,2,3) for i in take)
    # Only the identity arm uses the complete target surface. For a complete
    # transplant, the target contributes geometry but no palette or internal marks.
    x=artwork(lib,a,p['ink']) if -1 in take else np.zeros((N,N,3),'f')
    y=artwork(lib,b,p['ink']) if max(take)>=0 else None
    if y is not None and p['reflect']:y=y[:,::-1]
    donor_cells=np.zeros((N,N),bool)
    for j,i in enumerate(take):
        if i==-1:continue
        if i==-2:x[g==j]=lib.get(b)['clay'];continue
        target,origin=transport(g==j,h==i)
        x[target]=y[origin]
        if collect:donor_cells[origin]=True
    if collect:return x,g,h,donor_cells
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

def paint_part(lib,p,method):
    raw,mask=compose(lib,p,method)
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


class Painter(Engine):
    def __init__(self,method='matched'):
        if method not in ARMS:raise ValueError(method)
        self.method=method
        self.old=reserved()
        self.terms=self.known=supplied()
        self.lib=Bank()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        for q in p['layers']:choose(self.lib,q)
        return p
    def render(self,p):
        return render(None,p,p['policy'],paint_object=lambda db,q,ink,style:paint_part(self.lib,q,q.get('override',style)))
