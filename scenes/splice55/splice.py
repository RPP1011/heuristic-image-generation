"""Fit-free two-donor synthesis. The same inspector can replay every cut and its cost."""
from motif import *
from plan import read,save,sha

N=192
class Atlas:
    def __init__(self,path='atlas.zip'):
        self.z=zipfile.ZipFile(path)
        self.db=json.loads(self.z.read('bank.json'))
    @lru_cache(100)
    def get(self,i,flip=False):
        def load(suffix,flag):
            d=cv.imdecode(np.frombuffer(self.z.read(str(i)+suffix),np.uint8),flag)
            return d[:,::-1].copy() if flip else d
        return load('.webp',cv.IMREAD_COLOR).astype('f'),load('.png',cv.IMREAD_GRAYSCALE)

def select(atlas,program):
    scene=copy.deepcopy(program)
    for j,p in enumerate(scene['layers']):
        r=atlas.db[p['kind']][p['view']]
        rng=np.random.default_rng(scene['seed']+1723+j)
        pairs=r['pairs']
        pick=int(np.argmax([float(v[3]) for v in pairs]+rng.gumbel(size=len(pairs))*.36))
        a,b,flip,_=pairs[pick]
        if rng.random()<.5:a,b=b,a
        p.update(donors=[a,b],reflect=flip,slot=pick,share=round(float(rng.uniform(.39,.61)),4),
                 images=[r['samples'][str(k)]['image'] for k in (a,b)])
    return scene

def path(cost):
    # Shortest path through the discrepancy field, one sample per row.
    n=cost.shape[0]
    d=cost[0]
    back=[]
    for row in cost[1:]:
        prev=np.pad(d,1,constant_values=1.e6)
        alts=np.stack([prev[:-2]+.06,d,prev[2:]+.06])
        back.append(alts.argmin(0)-1)
        d=row+alts.min(0)
    x=d.argmin()
    best=float(d[x])
    out=[x]
    for v in reversed(back):x=x+v[x];out.append(x)
    return best,np.array(out[::-1])

def contour(m,n,first,second,p):
    # Low cost in agreement regions, high cost through detail or mismatched boundaries.
    union=(m>0)|(n>0)
    error=np.abs(first-second).mean(2)/64
    detail=sum(np.abs(cv.Laplacian(blur(gray(z),1.),cv.CV_32F)) for z in [first,second])/55
    cost=.2+union*(.24+blur(error+detail,1.8))+2.6*blur(((m>0)!=(n>0)).astype('f'),1.5)
    candidates=[]
    for axis in [0,1]:
        C=resize(cost.T if axis else cost,96)
        A=resize((union.T if axis else union).astype('f'),96)
        cdf=np.cumsum(A.sum(0))/max(1,A.sum())
        e,line=path(C+18*(cdf-p['share'])**2)
        val=blur(cv.resize(line.astype('f').reshape(-1,1),(1,N)),1.).reshape(-1)
        signed=(val[:,None]+.5)*2-(np.arange(N,dtype='f')+.5)
        if axis:signed=signed.T
        # Slight preference for cutting perpendicular to the long axis.
        penalty=(.15 if (p['ratio']>1)==bool(axis) else 0.)
        candidates.append((e/96+penalty,axis,line,signed))
    _,axis,line,signed=min(candidates,key=lambda t:t[0])
    return axis,line,signed,cost

def match(a,b,ma,mb):
    # Transfer the low-frequency color cast only. Retain fine texture.
    def stats(pic,m):
        v=pic[m>0];return v.mean(0),v.std(0)+3
    x,u=stats(a,ma);y,v=stats(b,mb)
    center=(x+y)*.5
    return tuple(np.clip((pic-mu)*np.clip((u+v)*.5/sd,.8,1.24)+mu+np.clip(center-mu,-40,40),0,255)
            for pic,mu,sd in [(a,x,u),(b,y,v)])

def synth(atlas,p,mode='splice'):
    k,l=p['donors']
    meta=atlas.db[p['kind']][p['view']]['samples']
    r,t=[meta[str(i)]['ratio'] for i in (k,l)]
    p['ratio']=float(np.exp(np.log(r)*p['share']+np.log(t)*(1-p['share'])))
    first,m=atlas.get(k);second,n=atlas.get(l,p['reflect'])
    if mode=='single':
        p['ratio']=r
        return first,m.astype('f'),{}
    u,v=distance(m),distance(n)
    target=(u+v)*.5
    def reg(field,img):
        flow=register(resize(target,96)*.5,resize(field,96)*.5)
        y,x=np.indices((96,96),dtype='f')
        motion=resize(flow-np.stack([x,y],axis=2),N)*1.65
        y,x=np.indices((N,N),dtype='f')
        coords=np.stack([x,y],axis=2)+motion
        return warp(img,coords),warp(field,coords)
    a,ma=reg(u,first);b,mb=reg(v,second)
    a,b=match(a,b,ma,mb)
    axis,line,signed,cost=contour(ma,mb,a,b,p)
    weight=np.clip(.5+signed/7,0,1)
    if mode=='blend':weight[:]=.5
    if mode=='straight':
        coord=np.indices(m.shape)[0 if axis else 1]
        weight=np.clip(.5+(np.quantile(coord[(ma>0)|(mb>0)],p['share'])-coord)/7,0,1).astype('f')
    # Blend shape distances more broadly than appearance at the interface.
    field=ma*blur(weight,3.)+mb*blur(1-weight,3.)
    mask=np.clip(.5+field*.75,0,1)
    if mask.max()<.8:
        mask=np.maximum(ma,mb)>0
        mask=mask.astype('f')
    inside=mask>.5
    p['fraction']=round(float(weight[inside].mean()),5)
    p['interface']=dict(axis='y' if axis else 'x',line=line.tolist()) if mode=='splice' else None
    w=weight[:,:,None]
    fine=a*w+b*(1-w)
    slow=blur(weight,6)[:,:,None]
    low=blur(a,5)-blur(b,5)
    data=np.clip(fine+(slow-w)*low,0,255)
    return data,mask,dict(a=a,b=b,weight=weight,cost=cost,ma=ma,mb=mb)

def paint(atlas,p,mode='splice'):
    raw,mask,_=synth(atlas,p,mode)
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
def picture(atlas,scene,mode='splice'):
    return render(None,scene,mode,paint_object=lambda db,p,ink,style:paint(atlas,p,style))
