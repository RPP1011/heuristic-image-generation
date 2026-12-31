"""Generate an object from a shared shape/color model without using a source image at runtime."""
import numpy as np,cv2 as cv,zipfile,json,base64
from functools import lru_cache
from vista import Vista
from alloy import Alloy
from framing import arrange
METHODS=['vista','joint','center','whole','split','tessera']
S=48
class Forest:
    def __init__(self):
        self.z=zipfile.ZipFile('trees.zip')
        self.db=json.loads(self.z.read('groups.json'))
        self.planner=json.loads(self.z.read('planner.json'))
    @lru_cache(80)
    def record(self,name):return self.z.read(name)
    def attach(self,q):
        key=q['kind']+'_'+str(q['view'])
        spec=json.loads(self.record(key).split(b'\n',1)[0])
        n=len(spec['rows'])-1
        q['tree']=dict(key=key,rms=spec['rms'],ids=spec['ids'],images=spec['images'],
                       boxes=[r[1] for r in spec['rows'][1:]],shape=[0.]*n,color=[0.]*n)
        q['source_ratios']=[spec['ratio']]*2

def record(lib,q):
    k=q['tree']['key']
    return base64.b64decode(lib.p['models'][k]) if hasattr(lib,'p') else lib.record(k)

def unpack(data):
    header,d=data.split(b'\n',1)
    v=json.loads(header)
    parts=[];total=np.zeros((S,S,1),'f')
    for level,box,(l,t,r,b),offset in v['rows']:
        a=np.zeros((S,S,4),'f')
        a[t:b,l:r]=np.frombuffer(d,np.int8,count=(r-l)*(b-t)*4,offset=offset).reshape(b-t,r-l,4)
        if level=='part':
            x,y,w,h=box
            mask=np.zeros((S,S),'f')
            mask[y:y+h,x:x+w]=1
            weight=cv.GaussianBlur(mask,(7,7),1.35)[:,:,None]
            a*=weight;total+=weight
        parts.append(a)
    if len(parts)>2:
        assert np.min(total)>.99
        for a in parts[2:]:a/=total
    return v,parts

def decode(lib,q):
    op=q['tree']
    v,parts=unpack(record(lib,q))
    base=parts[0].copy()
    assert len(op['shape'])==len(op['color'])==len(parts)-1
    for a,x,y in zip(parts[1:],op['shape'],op['color']):
        base[:,:,0]+=x*a[:,:,0]
        base[:,:,1:]+=y*a[:,:,1:]
    z=cv.resize(base,(192,192),interpolation=cv.INTER_CUBIC)
    inside=z[:,:,0]>0
    if inside.sum()<180:
        inside=cv.resize(parts[0][:,:,0],(192,192))>0
    # Extreme disagreement can erase a thin object. Retain the highest support pixels.
    if inside.sum()<180:inside=z[:,:,0]>=np.partition(z[:,:,0].ravel(),-250)[-250]
    # Suppress tiny detached islands below 0.35 percent of object area.
    n,lab,stats,_=cv.connectedComponentsWithStats(inside.astype('uint8'))
    mask=stats[:,4]>=min(inside.sum()*.0035,stats[1:,4].max());mask[0]=False
    inside=mask[lab]
    c=z[:,:,1:].copy()
    lum=c[:,:,0];avg=lum[inside].mean()
    lum[:]=128+avg+1.3*(lum-avg)+.65*(lum-cv.GaussianBlur(lum,(0,0),2.6))
    c[:,:,1:]+=.5
    return np.clip(cv.cvtColor(c,cv.COLOR_YCrCb2BGR),0,255),inside,.5

def vary(q,m):
    op=q['tree']
    n=len(op['shape'])
    rng=np.random.default_rng(q['grain_seed']+721323)
    a=(np.clip(rng.normal(size=n),-1.65,1.65)*1.12).round(5)
    if m=='center':a[:]=0
    if m=='whole':a[1:]=0
    b=a.copy()
    if m=='split':b[1:]*=-1
    op.update(shape=a.tolist(),color=b.tolist())

class Tessera(Vista):
    trees_only=True
    def __init__(self,method='tessera'):
        assert method in METHODS[2:]
        super().__init__()
        self.method72=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method72']=self.method72
        # Freeze placement on mean shapes across all four grammar variants.
        arrange(self.lib,p)
        for q in p['layers']:
            if 'figure' in q:q.pop('tree',None)
            else:vary(q,self.method72)
        return p

def engine(m):
    return Alloy(m) if m in METHODS[:2] else Tessera(m)
