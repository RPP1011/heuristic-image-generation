"""Register independent cropped prop layers to observed silhouettes and adjust contact."""
import cv2 as cv,numpy as np

def warp(q,im,m):
    u=q['transform86'];h,w=m.shape
    matrix=cv.getRotationMatrix2D(((w-1)/2,(h-1)/2),u['angle'],1.)
    n=int(np.ceil(np.hypot(w,h)))
    matrix[:,2]+=[(n-w)*.5,(n-h)*.5]
    if u['flip']:matrix[:,0]*=-1;matrix[:,2]-=matrix[:,0]*(w-1)
    # Premultiplication avoids a dark fringe.
    def op(a):return cv.warpAffine(a,matrix,(n,n))
    alpha=op(m.astype('f'))
    pixels=op(im.astype('f')*m[:,:,None])
    data=np.clip(pixels/np.maximum(.001,alpha[:,:,None]),0,255).astype(im.dtype)
    return data,alpha,round(1024*q['x']-n*.5),round(1024*q['y']-n*.5)

def landmarks(q):
    xy=np.array(q['figure']['xy'])
    return np.vstack([xy,xy[7:9].mean(0),xy[1:3].mean(0)])

def orient(lib,prop,target):
    from gesture import prop_layer
    im,m,x,y=prop_layer(lib,prop)
    h,w=m.shape;n=max(h,w)
    sy,sx=np.where(m>.5)
    if not len(sx):return
    a=np.zeros((n,n),'f')
    y=(n-h)//2;x=(n-w)//2;a[y:y+h,x:x+w]=m
    a=cv.resize(a,(32,32),interpolation=cv.INTER_AREA)
    # Compare masks in their tight common frame, retaining the observed prop aspect ratio.
    def test(theta,flip):
        r=cv.getRotationMatrix2D((15.5,15.5),theta,1.)
        z=cv.warpAffine(a[:,::-1] if flip else a,r,(32,32))
        yy,xx=np.where(z>.45)
        if not len(xx):return -10.,0.
        x0,y0,x1,y1=xx.min(),yy.min(),xx.max()+1,yy.max()+1
        sz=max(y1-y0,x1-x0)
        scale=30/sz
        z=cv.warpAffine(z,np.array([[scale,0,15.5-.5*scale*(x0+x1-1)],[0,scale,15.5-.5*scale*(y0+y1-1)]]),(32,32))
        iou=np.minimum(z,target).sum()/max(1.,np.maximum(z,target).sum())
        return float(iou)-abs(theta)*.00095-.009*flip,float(iou)
    angles=(0,-12,12,-24,24,-40,40,-60,60,-90,90)
    best=max((test(theta,flip),theta,flip) for theta in angles for flip in (False,True))
    before=test(0,False)[1]
    if best[1] or best[2]:
        prop['transform86']=dict(angle=best[1],flip=best[2],before=round(before,5),after=round(best[0][1],5))
    return [round(before,5),round(best[0][1],5)]

def pin(lib,actor,prop,distances):
    from gesture import prop_layer
    _,mask,x,y=prop_layer(lib,prop)
    u,v=np.where(mask>.45)
    if not len(u):return
    body=landmarks(actor);s=actor['extent']*1024
    # Let the observation determine which body parts matter. Avoid forcing contact on distant poses.
    eps=.095
    selected=np.flatnonzero(distances<eps)
    if not len(selected):return
    points=np.stack([v+x,u+y],1)
    # Search translations around the measured slot. Penalize newly missing contacts.
    dt=cv.distanceTransform(np.pad((mask<.45).astype('uint8'),192,constant_values=1),cv.DIST_L2,3)
    radius=min(128.,.17*s,.39*prop['extent']*1024)
    step=np.linspace(-radius,radius,23)
    xx,yy=np.meshgrid(step,step)
    shifts=np.stack([xx.ravel(),yy.ravel()],1)
    # Dedicated candidates for small features that fall between grid points.
    precise=[]
    for k in selected:
        delta=body[k]-points
        precise.append(delta[np.argmin((delta*delta).sum(1))])
    shifts=np.vstack([np.zeros(2),shifts,np.clip(precise,-radius,radius)])
    ij=np.rint(body[None,:,:]-shifts[:,None,:]-[x,y]+192).astype(int)
    d=dt[np.clip(ij[:,:,1],0,dt.shape[0]-1),np.clip(ij[:,:,0],0,dt.shape[1]-1)]/s
    near=np.minimum(d[:,selected],.29)
    weights=1/(.036+distances[selected])
    penalty=np.maximum(0,near-np.minimum(.035,.4*distances[selected]))
    loss=penalty@weights/weights.sum()+.016*(shifts**2).sum(1)/max(1,radius**2)
    proposed=np.array([prop['x'],prop['y']])+shifts/1024
    loss[np.any((proposed<.035)|(proposed>.965),1)]=99
    j=int(loss.argmin())
    prop['x'],prop['y']=map(float,proposed[j])
    return dict(joints=selected.tolist(),delta=shifts[j].round(4).tolist(),gap=[round(float(near[t].mean()),5) for t in (0,j)])
