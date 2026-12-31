"""Common ground plane and contact shadows for a program's object layers."""
from mathops import *
from scenery import paint,finish

def layer(dst,im,matte,x,y):
    H,W=matte.shape
    x0=max(0,x);y0=max(0,y);x1=min(1024,x+W);y1=min(1024,y+H)
    if x1<=x0 or y1<=y0:return
    s=np.s_[y0-y:y1-y,x0-x:x1-x]
    a=matte[s][:,:,None]
    bg=dst[y0:y1,x0:x1]
    bg[:]=rgbbyte(bg*(1-a)+im[s]*a)

def render_scene(program,painter):
    background,ink=paint(program)
    bg=resize(background,256).astype('f')
    y,x=np.indices((256,256),dtype='f')/255
    gain=1.06-.19*((x-.4)**2+(y-.43)**2)-.06*y
    bg=rgbbyte(resize(blur(bg,1.55)*gain[:,:,None],1024))
    layers=program['layers']
    elevated=program['setting']=='sky' or program['relation'] in ('above','below')
    align=len(layers)<=3 and not elevated
    prepared=[]
    for p in layers:
        raw,m=painter(p)
        iy,ix=np.where(m>.5)
        if not len(ix):continue
        H,W=m.shape
        left=round(p['x']*1024-W/2)
        top=round(p['y']*1024-H/2)
        if align:
            horizon=round((.764 if len(layers)>1 else .825)*1024)
            top=round(max(24-iy.min(),horizon-iy.max()))
        foot=int(iy.max())
        center=float(ix[iy>foot-max(4,int(.05*H))].mean())
        base=top+foot
        if not elevated:
            transform=np.array([[1,-.25,24+foot*.25],[0,-.15,8+foot*.15]],'f')
            shadow=cv.warpAffine(m,transform,(W+H//3+60,H//5+40))
            shadow=blur(shadow,7.)
            layer(bg,np.broadcast_to(np.array(ink,'f'),(*shadow.shape,3)),.27*shadow,left-24,base-6)
            r=int(np.ptp(ix)*.31)+7
            core=np.zeros((48,2*r+30),'f')
            cv.ellipse(core,(r+15,24),(r,6),0,0,360,1.,-1)
            layer(bg,np.broadcast_to(np.array(ink,'f'),(*core.shape,3)),.43*blur(core,5.),round(left+center-r-15),base-23)
        rim=np.clip(m-blur(m,4.),0,.5)
        raw=rgbbyte(raw.astype('f')*(1.04-.14*rim[:,:,None])+2)
        prepared.append((raw,m,left,top))
        p['placement']=[left,top]
    for a in prepared:layer(bg,*a)
    return finish(bg,program['seed'])