"""A rigid prop with a free point of contact. The search sees masks and joints only."""
from surround import Places,replace_background
from stencil import *
from contextlib import nullcontext

def support(a):
    m,s=silhouette(a)
    return m[3:4+round(a['box'][3]*s),3:4+round(a['box'][2]*s)]

def surface(atlas,q):
    raw,mask,_=synth(atlas,q,'straight')
    if q['flip_surface']:raw=raw[:,::-1];mask=mask[:,::-1]
    if q.get('tone'):
        lum=gray(raw)
        raw=.25*raw+.75*(color(COLORS[q['tone']])+(lum-lum.mean())[:,:,None])
    return rgbbyte(raw),mask

def solve(W,p,mask):
    a,b=np.array(p['contact'],float)
    person,item=p['layers']
    A=W.shapes[str(person['person'])]
    B=W.shapes[str(item['object'])]
    unit=max(a[2:])
    ratio=np.clip(item['ratio'],.08,12.5)
    length=np.clip(max(b[2:]),unit*.42,unit*1.55)
    wh=length*np.array([min(1,ratio),min(1,1/ratio)])
    home=b[:2]-a[:2]+.5*(b[2:]-wh)
    gap=.10*unit
    far=np.array([a[2]+gap,a[3]-wh[1]])
    role=p['role']
    if role=='side':
        home=far
        goal=far
    else:
        # Pick the annotated joint closest to the visible prop, before fitting a new surface.
        joints={'ride':[7,8],'seat':[7,8],'hand':[5,6],'board':[11,12]}[role]
        xy=np.array(A['points'])-a[:2]
        def cloud(m,size):
            v=np.argwhere(m>.5)[:,::-1]
            assert len(v)
            return (v+.5)*size/np.array(m.shape[::-1])
        oldpixels=cloud(support(B),b[2:])+b[:2]-a[:2]
        def dist(i):return float(np.linalg.norm(oldpixels-xy[i],axis=1).min())
        joint=min(joints,key=dist)
        anchor=xy[joint]
        # Search 2D translations. Correlation counts pixels hidden by the actor.
        s=112/unit
        def thumb(m,size):
            return (cv.resize(m,tuple(np.maximum(2,np.rint(size*s).astype(int))))>.5).astype('f')
        actor=thumb(support(A),a[2:])
        obj=thumb(mask,wh)
        h,w=obj.shape
        blocked=cv.matchTemplate(np.pad(actor,((h,h),(w,w))),obj,cv.TM_CCORR)/max(1,obj.sum())
        pts=cloud(mask,wh)
        tip=pts[np.linalg.norm(pts+home-anchor,axis=1).argmin()]
        aim=anchor-tip
        # A local grid around the exact snap and the empirical center.
        delta=np.mgrid[-14:15,-14:15].reshape(2,-1).T*(unit/56)
        choices=np.vstack([aim+delta,home+delta])
        ix,iy=np.rint(choices*s).astype(int).T
        over=blocked[np.clip(iy+h,0,blocked.shape[0]-1),np.clip(ix+w,0,blocked.shape[1]-1)]
        # Distance from the joint to the nearest piece of the moving object.
        pad=160
        field=cv.distanceTransform(1-np.pad(obj.astype('uint8'),((pad,pad),(pad,pad))),cv.DIST_L2,5)
        x,y=np.rint((anchor-choices)*s).astype(int).T
        error=field[(y+pad).clip(0,h+2*pad-1),(x+pad).clip(0,w+2*pad-1)]/112.
        move=np.linalg.norm(choices-home,axis=1)/unit
        free=.055 if role in ('ride','seat') else .016
        cost=4.5*error+move+2.7*np.maximum(0,over-free)
        best=cost.argmin()
        goal=choices[best]
        p['fit']=dict(joint=joint,anchor=anchor.tolist(),occluded=round(float(np.clip(over[best],0,1)),5),
                      residual=round(float(error[best]),5),shift=round(float(move[best]),5))
    # One scale shared by the three counterfactual placements, including all interpolants.
    spans=[np.maximum(a[2:],v+wh)-np.minimum(0,v) for v in (far,goal,home)]
    scale=float(np.min([886,824]/np.max(spans,axis=0)))
    p.update(original=p['contact'],gap=gap,scale=scale,
             center=home.tolist(),snap=goal.tolist(),contact=[[0.,0.,*a[2:]],[0.,0.,*wh]])
    place(p,0. if p['engine']=='apart' else 1.)

def place(p,strength):
    if 'snap' in p:
        p['contact'][1][:2]=p['center' if p['engine']=='center' else 'snap']
    layout(p,strength)

def program(db,atlas,W,text,seed,method,places=None):
    p=build(db,atlas,W,text,seed,'straight' if method=='straight' else 'stencil')
    p['engine']=method
    pic=None
    if p['active'] and method!='stencil':
        pic=surface(atlas,p['layers'][1])
        solve(W,p,pic[1])
    if method in ('context','wash'):places.plan(p)
    return p,pic

def backdrop(places,p):
    photo=places.backdrop(p)
    if p['engine']=='context':return photo
    canvas,_=background(p)
    # Match broad colors. Keep more context detail at the sides than behind the figure.
    small=resize(photo,160).astype('f')
    low=blur(small,3.)
    pattern=resize(canvas,160).astype('f')
    y,x=np.indices((160,160),dtype='f')
    weight=np.clip(.48+.35*((x-80)**2+(y-80)**2)/6400,.48,.83)[:,:,None]
    tinted=low+.28*(pattern.mean((0,1))-low.mean((0,1)))+.64*(small-low)
    return rgbbyte(canvas.astype('f')*(1-resize(weight[:,:,0],1024)[:,:,None])+resize(weight*tinted,1024))

def generate(atlas,W,p,pic=None,places=None):
    ctx=replace_background(backdrop(places,p)) if 'context' in p else nullcontext()
    with ctx:
        if not p['active'] or p['engine']=='stencil':return scene_image(atlas,W,p)
        if pic is None:pic=surface(atlas,p['layers'][1])
        # Reuse all of Stencil's shadows, filtering, depth ordering and final grain.
        class Layers:
            person=W.person
            def object(self,*args):return pic
        return scene_image(atlas,Layers(),p)
