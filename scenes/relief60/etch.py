"""Exploratory follow-up. Extract up to 96 short, signed interior ink paths per sample."""
from relief import *
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from plan import sha

def extract(src,k):
    x,m=src.get(k)
    v=gray(x)
    # Separate bright and dark ridges by their contrast to a wider surround.
    core=cv.erode((m>0).astype('uint8'),np.ones((3,3),'uint8'))
    lines=[]
    for sigma,width in [(.6,1),(1.2,2)]:
        delta=blur(v,sigma)-blur(v,3*sigma)
        for sign in (1,-1):
            energy=sign*delta
            a=((energy>12)&(core>0)).astype('uint8')
            contours,_=cv.findContours(a,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
            for points in contours:
                if len(points)<9:continue
                xy=points[:,0]
                strength=float(np.mean(energy[xy[:,1],xy[:,0]]))
                path=cv.approxPolyDP(points,.8,True).reshape(-1,2)
                if len(path)<2:continue
                # Single-pixel traces need a stroke even when their enclosed area vanishes.
                weight=strength*np.sqrt(len(points))/(1+len(path)*.022)
                lines.append((weight,round(sign*min(92,1.7*strength)),width,path.flatten().tolist()))
    return [[level,w,p] for _,level,w,p in sorted(lines,reverse=True)[:96]]

def compile_strokes():
    from graft import Banks
    from splice import Atlas
    src=Banks(Atlas(),Atlas('regions.zip'))
    ids=sorted({int(k) for views in src.db.values() for row in views for k in row['samples']})
    nums=[]
    with zipfile.ZipFile('strokes.zip','w') as z,ThreadPoolExecutor(4) as pool:
        for k,lines in zip(ids,pool.map(lambda k:extract(src,k),ids)):
            z.writestr(zipfile.ZipInfo(str(k)+'.json',date_time=(2020,1,1,0,0,0)),
                       json.dumps(lines,separators=(',',':')).encode(),compress_type=zipfile.ZIP_DEFLATED)
            nums.append(len(lines))
    path=Path('strokes.zip')
    print(len(ids),sum(nums),path.stat().st_size,sha(path.read_bytes()),'STROKES')

def ink(lines):
    ink=np.zeros((N,N),'f')
    for level,w,points in reversed(lines):
        p=np.array(points,'i').reshape(-1,2)
        cv.fillPoly(ink,[p],float(level))
        if w>1:cv.polylines(ink,[p],True,float(level),w)
    return blur(ink,.53)

class Pen(Library):
    def __init__(self):
        super().__init__()
        self.z2=zipfile.ZipFile('strokes.zip')
    @lru_cache(128)
    def strokes(self,k):return json.loads(self.z2.read(str(k)+'.json'))

def etched(lib,p):
    pic,m=surface(lib,p,'print')
    delta=ink(lib.strokes(p['donors'][0]))
    return np.clip(pic+p.get('ink',1.)*delta[:,:,None],0,255),m

def etch_paint(lib,p,method):
    raw,mask=etched(lib,p)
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


class Etcher(Engine):
    def __init__(self):
        self.method='etch'
        self.old=reserved()
        self.terms=self.known=supplied()
        self.lib=Pen()
    def render(self,p):
        return render(None,p,'etch',paint_object=lambda db,q,ink,style:etch_paint(self.lib,q,style))
if __name__=='__main__':compile_strokes()