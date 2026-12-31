"""Paint a fully dressed actor from joint coordinates, outline evidence and a palette."""
import cv2 as cv,numpy as np
from functools import lru_cache
from drape import library,combine,transfer
from actor import bgr,unit
from context import Context

METHODS=['context','rig','nearest','blend','sculpt','atelier']
SIZE=256
@lru_cache(3)
def grid(n):
    y,x=np.mgrid[:n,:n].astype('f')
    return x,y

def frame(xy,unit_px,n):
    lo=xy.min(0);hi=xy.max(0)
    extent=max(float(max(hi-lo)+1.07*unit_px),16.)
    center=(lo+hi)*.5
    return ((xy-center)*(n/extent)+n*.5).astype('f'),unit_px*n/extent,center,extent

def rig(xy,u,face,n):
    x,y=grid(n)
    neck=xy[1:3].mean(0);pelvis=xy[7:9].mean(0)
    direction=unit(xy[0]-neck)
    if np.linalg.norm(direction)<.5:direction=np.array([0.,-1.],'f')
    head=neck+direction*np.clip(np.linalg.norm(xy[0]-neck),.27*u,.54*u)-[.027*face*u,.02*u]
    parts=[]
    def segment(a,b,r,s,code,bias=0):
        dx,dy=b-a
        t=np.clip(((x-a[0])*dx+(y-a[1])*dy)/max(1.,dx*dx+dy*dy),0,1)
        d=np.sqrt((x-a[0]-dx*t)**2+(y-a[1]-dy*t)**2)
        width=(r+(s-r)*t)*u
        parts.append((width-d,code,t,width,bias*u))
    for j in (0,1):
        hip,knee,ankle=xy[7+j],xy[9+j],xy[11+j]
        segment(hip,knee,.177,.115,1)
        segment(knee,ankle,.126,.083,1)
        segment(ankle+[-face*.035*u,.045*u],ankle+[face*.20*u,.094*u],.104,.074,2,.055)
    sw=np.clip(.42*np.linalg.norm(xy[1]-xy[2])/u+.099,.216,.39)
    hw=np.clip(.41*np.linalg.norm(xy[7]-xy[8])/u+.113,.206,.329)
    segment(xy[7],xy[8],.152,.152,1)
    segment(neck*.89+pelvis*.11,pelvis*.88+neck*.12,sw,hw,3,.016)
    segment(xy[1],xy[2],.159,.159,3)
    segment(neck,head,.114,.127,4,.035)
    for j in (0,1):
        a,e,w=xy[1+j],xy[3+j],xy[5+j]
        segment(a,e,.132,.083,5+j,.067)
        segment(e,w,.091,.055,7+j,.082)
        segment(w,w+unit(w-e)*u*.115,.066,.061,9+j,.1)
    dx=(x-head[0])/.183;dy=(y-head[1])/.238
    parts.append(((u-np.sqrt(dx*dx+dy*dy))*.2,11,np.zeros_like(x),.2*u,.12*u))
    shape=np.maximum.reduce([a for a,*_ in parts]).astype('f')
    depth=np.full_like(x,-1e4);kind=np.zeros_like(x,'uint8');along=np.zeros_like(x)
    height=np.zeros_like(x)
    for sdf,k,t,width,bias in parts:
        score=sdf+bias
        if k in (7,8,9,10):score+=.255*u*np.clip(.7+sdf/(.042*u),0,1)
        if k==11:score+=.20*u*np.clip(.7+sdf/(.05*u),0,1)
        take=score>depth
        kind[take]=k;along[take]=t[take];depth[take]=score[take]
        height[take]=np.sqrt(np.maximum(0,width**2-(width-sdf)**2))[take]+bias
        if k in (7,8,9,10):height[take]+=.19*u
    return shape,kind,along,height,head

def shape(xy,r,method,n=SIZE):
    coords,u,center,extent=frame(xy,r['scale'],n)
    prior,kind,t,height,head=rig(coords,u,r['face'],n)
    if method=='rig':sdf=prior
    else:
        cases=r['patterns'][:1 if method=='nearest' else 5]
        values=transfer(coords,cases,n)
        sdf=combine(values,prior,cases)
    return sdf,kind,t,height,head,u,coords,center,extent

def paint(r):
    m=r['style80'];pal=r['palette'];f=r['face']
    sdf,k,t,h,head,u,points,center,extent=shape(np.array(r['xy']),r,m)
    x,y=grid(SIZE)
    coats=(k==3)|((k>=5)&(k<=6)&(t<.70))
    neck=points[1:3].mean(0);hips=points[7:9].mean(0)
    ax=unit(hips-neck)
    waist=(x-hips[0])*ax[0]+(y-hips[1])*ax[1]
    coats[k==3]&=waist[k==3]<.015*u
    legs=(k==1)|((k==3)&~coats)
    headmask=k==11
    hair=headmask&((y<head[1]-.105*u+.115*(head[0]-x)*f)|((x-head[0])*f<-.132*u))
    fabric=coats|legs
    out=np.empty((SIZE,SIZE,3),'f')
    out[:]=bgr(pal['skin'])
    for mask,key in [(legs,'pants'),(coats,'shirt'),(k==2,'shoe'),(hair,'hair')]:
        out[mask]=bgr(pal[key])
    if m in ('sculpt','atelier'):
        # Round the forms, casting a narrow contact shadow at seams.
        height=cv.GaussianBlur((.58*h+.42*np.maximum(0,sdf)).astype('f'),(0,0),max(1.,u*.034))
        dx=cv.Sobel(height,cv.CV_32F,1,0,scale=.125)
        dy=cv.Sobel(height,cv.CV_32F,0,1,scale=.125)
        norm=np.sqrt(1+dx*dx+dy*dy)
        lambert=(.48*dx+.62*dy+.62)/norm
        light=.67+.52*np.clip(lambert,-.3,1.)
        light*=.8+.2*np.clip(sdf/(u*.05),0,1)
        out*=light[:,:,None]
        out+=6*np.maximum(0.,.2-lambert)[:,:,None]*np.array([1.3,.87,.65],'f')
    if m=='atelier':
        # Tangential cloth folds follow the pose and vary across limbs.
        phase=r['images'][0]%173
        rng=np.random.default_rng(int(r['images'][0])+8063)
        a=cv.resize(rng.normal(size=(9,9)).astype('f'),(SIZE,SIZE),interpolation=cv.INTER_CUBIC)
        weave=np.cos(3.5*x+.6*y)*.022+np.sin(2.3*y+.55*x)*.021
        folds=.08*np.sin(26*t+a+phase)+.05*np.sin(61*t+.7*a)+weave
        out[fabric]*=(1+folds[fabric,None])
        # Hem, shoe soles and a contrasting collar.
        out[(k==3)&(abs(waist)<u*.022)]*=.65
        out[((k==5)|(k==6))&(t>.58)&(t<.68)]*=.69
        if pal['band']:
            band=(k==3)&(t>.24)&(t<.30)
            out[band]=out[band]*.53+[89,94,105]
        out[hair]*=(1+.11*np.sin(2*x+.45*y+a))[hair,None]
        out=np.ascontiguousarray(np.clip(out,0,255).astype('uint8'))
        def point(px,py):return tuple(np.rint(head+[f*u*px,u*py]).astype(int))
        def line(x0,y0,x1,y1,c,w=.014):
            cv.line(out,point(x0,y0),point(x1,y1),c,max(1,round(u*w)),cv.LINE_AA)
        ink=bgr(pal['hair'])
        # Brow, eye, bridge, ear and lips. The face stays inside the learned outline.
        line(.024,-.04,.117,-.049,ink,.022)
        line(.051,-.015,.103,-.018,(165,190,210),.022)
        line(.088,-.019,.092,-.013,(22,20,18),.022)
        if abs(points[0,0]-points[1:3,0].mean(0))<.089*u:
            line(-.086,-.042,-.024,-.047,ink,.018)
            line(-.067,-.017,-.048,-.014,(22,20,18),.019)
        line(.12,.008,.146,.061,(91,89,149),.013)
        line(.146,.061,.109,.065,(56,55,103),.011)
        line(.084,.113,.139,.105,(46,41,99),.017)
        cv.ellipse(out,point(-.117,.028),(max(1,round(.027*u)),max(1,round(.048*u))),0,0,360,bgr(pal['skin']),-1,cv.LINE_AA)
        line(-.122,.009,-.117,.034,(72,78,147))
        neck=points[1:3].mean(0);hips=points[7:9].mean(0)
        axis=unit(hips-neck);side=np.array([axis[1],-axis[0]])
        for sign in (-1,1):
            a=neck+sign*side*u*.119;b=neck+axis*u*.162
            cv.line(out,tuple(a.round().astype(int)),tuple(b.round().astype(int)),(177,189,196),max(1,round(u*.023)),cv.LINE_AA)
    return np.clip(out,0,255).astype('uint8'),np.clip(.5+sdf/1.55,0,1),center,extent

def draw_figure(img,r,front=None):
    if front is not None:raise ValueError('Context uses a single actor pass')
    rgb,alpha,center,size=paint(r)
    if "light85" in r:
        from pigment import dye
        rgb=dye(rgb,alpha>.5,r)
    n=max(4,int(round(size)))
    x,y=np.rint(center-n*.5).astype(int)
    l=max(0,x);right=min(img.shape[1],x+n);top=max(0,y);b=min(img.shape[0],y+n)
    if right<=l or b<=top:return
    a=cv.resize(alpha,(n,n),interpolation=cv.INTER_LINEAR)[top-y:b-y,l-x:right-x,None]
    v=cv.resize(rgb,(n,n),interpolation=cv.INTER_CUBIC)[top-y:b-y,l-x:right-x]
    img[top:b,l:right]=np.clip(v*a+img[top:b,l:right]*(1-a),0,255).astype('uint8')

class Tailor(Context):
    def __init__(self,method='atelier'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('context')
        self.method80=method
        if method not in ('context','rig'):library()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method80']=self.method80
        if self.method80=='context':return p
        blocked={i for l in p['layers'] for i in l['images']+l.get('figure',{}).get('images',[])}
        for q in p['layers']:
            r=q.get('figure')
            if not r:continue
            r['style80']=self.method80
            if self.method80!='rig':
                r['patterns']=library().retrieve(np.array(r['xy']),blocked)
        return p
def engine(m):return Tailor(m)
