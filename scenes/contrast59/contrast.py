"""Decouple word selection and two-source rendering. No evaluators are imported."""
import graft
from graft import *
from splice import synth
from motif import color,render
ENGINES=['blind','contrast','named','single','whole','transfer']

def bands(atlas,p):
    # Register the pair once. No texture seam survives in this renderer.
    _,_,r=synth(atlas,p,'straight')
    a,b=r['a'],r['b']
    d,e=r['ma'],r['mb']
    t=float(p['share'])
    # Both partners shape the boundary. The more similar the forms, the larger
    # the contribution of the second. Clamp deformation at unsupported features.
    u=(d>0);v=(e>0)
    overlap=float((u&v).sum()/max(1,(u|v).sum()))
    beta=(1-t)*(.37+.47*overlap)
    distance=d+beta*np.clip(e-d,-24.,24.)
    m=np.clip(.5+.75*distance,0,1).astype('f')
    if m.max()<.8:m=u.astype('f')
    # Preserve high frequencies of A, interpolate lower bands after color matching.
    def smooth(x,s):return resize(blur(resize(x,48),s),192)
    coarse=(smooth(b,4)-smooth(a,4))
    medium=smooth(b,1.4)-smooth(a,1.4)-coarse
    detail=a-smooth(a,1.4)
    raw=a+(1-t)*(.92*coarse+.30*medium)+.06*detail
    p['bands']=dict(second_outline=round(beta,6),iou=round(overlap,6),
                    second_low=round((1-t)*.92,6),second_middle=round((1-t)*.30,6))
    p.pop('fraction',None)
    return np.clip(raw,0,255),m

def source(atlas,p,mode):
    if mode=='single':
        raw,mask,_=synth(atlas,p,'single')
        p['fraction']=1.
        return raw,mask
    return bands(atlas,p)

def paint(atlas,p,mode):
    raw,mask=source(atlas,p,mode)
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

class Engine(graft.Engine):
    def __init__(self,method):
        if method not in ENGINES:raise ValueError(method)
        super().__init__('blind' if method in ('blind','contrast','transfer') else 'named')
        self.arm=method
        if method in ('contrast','transfer'):
            self.terms=self.learned=read('learned')
    def plan(self,text,seed):
        p,pic=super().plan(text,seed)
        p['policy']=self.arm
        return p,pic
    def render(self,p,pic=None):
        if p['active'] or p['policy'] not in ('whole','transfer','single'):
            return super().render(p,pic)
        return render(None,p,p['policy'],paint_object=lambda db,q,ink,style:paint(self.atlas,q,style))
