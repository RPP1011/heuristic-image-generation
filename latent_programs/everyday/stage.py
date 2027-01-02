"""Objects + setting -> the repo's scene program. View frame: X right, Y up, Z away from the viewer, cm, origin under the subject."""
import numpy as np, cv2
S=192                                                                     # depth maps are 192 across the 256 frame
SOFT="*^~%$"
def clip(P,keep):
    """Cut a polygon by keep(p)>=0."""
    out=[]; d=[keep(p) for p in P]
    for i in range(len(P)):
        j=(i+1)%len(P)
        if d[i]>=0: out.append(P[i])
        if (d[i]>=0)!=(d[j]>=0): out.append(P[i]+(P[j]-P[i])*(d[i]/(d[i]-d[j])))
    return out
def frame_clip(xy,m=24):
    for a,s,l in ((0,1,-m),(0,-1,-256-m),(1,1,-m),(1,-1,-256-m)):
        if len(xy)<3: return None
        xy=clip(list(xy),lambda p:s*p[a]-l)
    return np.array(xy) if len(xy)>2 else None
class Camera:
    def __init__(s,mid,R,turn,pitch,far=3.4):
        a=np.radians(turn); s.rot=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); s.mid=np.array(mid,float); s.D=far*R; s.p=pitch; s.R=R; s.f=397.
        s.eye=s.mid+np.array([0,np.tan(pitch)*s.D,-s.D])@s.rot; s.eye[1]=max(s.eye[1],4.)
    def cam(s,P): Q=(np.atleast_2d(P)-s.eye)@s.rot.T; y,z=Q[:,1],Q[:,2]; return np.c_[Q[:,0],y*np.cos(s.p)+z*np.sin(s.p),z*np.cos(s.p)-y*np.sin(s.p)]
    def flat(s,C): return np.c_[128+s.f*C[:,0]/C[:,2],134-s.f*C[:,1]/C[:,2]]
    def px(s,P): return s.flat(s.cam(P))
    def poly(s,P):
        """3D polygon -> clipped picture polygon."""
        C=clip(list(s.cam(P)),lambda p:p[2]-s.D*.04)
        return None if len(C)<3 else frame_clip(s.flat(np.array(C)))
    def world(s,V): return np.atleast_2d(V).astype(float)@s.rot+[s.mid[0],0,s.mid[2]]              # view-aligned -> world
    @property
    def horizon(s): return float(np.clip(134-s.f*np.tan(s.p),-20,250))
def outline(quads):
    """The silhouette of many overlapping polygons, as one outline."""
    A=np.vstack(quads); lo,hi=A.min(0),A.max(0); w=max((hi-lo).max(),.05); k=float(np.clip(420/w,2.2,160)); n=(np.ceil((hi-lo)*k)+5).astype(int); m=np.zeros((n[1],n[0]),"u1")
    for q in quads: cv2.fillConvexPoly(m,cv2.convexHull(np.rint((q-lo)*k+2).astype("i4")),1)
    cs,H=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); o=max((i for i in range(len(cs)) if H[0][i][3]<0),key=lambda i:cv2.contourArea(cs[i])); c=cv2.approxPolyDP(cs[o],.9,True)[:,0].astype(float)
    for i in range(len(cs)):                                              # holes: joined to the outline by a zero-width cut
        if H[0][i][3]==o and cv2.contourArea(cs[i])>max(60,.004*cv2.contourArea(cs[o])):
            h=cv2.approxPolyDP(cs[i],.9,True)[:,0].astype(float)
            if len(h)<3: continue
            D=((c[:,None]-h[None])**2).sum(2); a,b=np.unravel_index(D.argmin(),D.shape); c=np.vstack([c[:a+1],h[b:],h[:b+1],c[a:]])
    return (c-2)/k+lo if len(c)>2 else None
def solid(rings,soft,cam):
    """Visible outlines of one part with their normals, and its depth map inside a small window."""
    C=[cam.cam(r) for r in rings]; near=cam.D*.05
    if min(c[:,2].min() for c in C)<near: return None
    X=[cam.flat(c) for c in C]; A=np.vstack(X)*S/256; x0,y0=np.floor(np.maximum(A.min(0),0)).astype(int); x1,y1=np.ceil(np.minimum(A.max(0),S-1)).astype(int)
    if x1<x0 or y1<y0: return None
    k=len(rings[0]); last=len(rings)-2; z=np.zeros((y1-y0+1,x1-x0+1),"f4"); gy,gx=np.mgrid[y0:y1+1,x0:x1+1]; faces=[]
    def add(Ci,Xi):
        xy=Xi*S/256; m=np.zeros(z.shape,"u1"); cv2.fillPoly(m,[np.rint(xy-[x0,y0]).astype("i4")],1); q=m>0
        co=np.linalg.lstsq(np.c_[xy,np.ones(len(xy))],1/Ci[:,2],rcond=None)[0]; v=gx[q]*co[0]+gy[q]*co[1]+co[2]; z[q]=np.maximum(z[q],np.clip(v,(1/Ci[:,2]).min(),(1/Ci[:,2]).max()))
    def normal(W,q):
        N=np.zeros(3)                                                     # Newell: fine for any polygon
        for i in range(len(q)): N+=np.cross(q[i],q[(i+1)%len(q)])
        l=np.linalg.norm(N); N=N/l if l>1e-12 else np.array([0,1.,0]); return N if N@(q.mean(0)-W)>=0 else -N
    for fn,r in (("top",last+1),("bottom",0)):
        W=(rings[last] if fn=="top" else rings[1]).mean(0); q=rings[r]; N=normal(W,q)
        if N@(cam.eye-q.mean(0))>0 and np.ptp(q,axis=0).max()>1e-6: faces.append((fn,X[r],N)); add(C[r],X[r])
    if soft in "*^%~$":                                                    # one rounded part: a silhouette, and depth from its slices
        sl=[np.vstack([X[j],X[j+1]]) for j in range(last+1)]; sil=outline(sl) if soft=="%" else cv2.convexHull(np.vstack(X).astype("f4"))[:,0].astype(float)
        cf=[C[0]]                                                         # long slices are cut finer, so a label lying on a bottle compares right
        for p,q in zip(C,C[1:]): n=int(np.clip(np.ceil(np.abs(q[:,2]-p[:,2]).max()/(.006*cam.D)),1,8)); cf+=[p+(q-p)*t for t in np.arange(1,n+1)/n]
        cc=np.stack(cf); X2=[cam.flat(c) for c in cf]; xx=np.stack(X2)*S/256-[x0,y0]; n1=np.roll(np.arange(k),-1); Q=np.stack([xx[:-1],xx[:-1][:,n1],xx[1:][:,n1],xx[1:]],2).reshape(-1,4,2); D=np.stack([cc[:-1,:,2],cc[:-1][:,n1,2],cc[1:][:,n1,2],cc[1:,:,2]],2).reshape(-1,4).mean(1)
        if soft=="$":                                                     # a mark painted on a surface: only the side that faces us exists
            qs=[(j,i) for j in range(last+1) for i in range(k) if (lambda q,m:(lambda N:N@(q.mean(0)-m)*(N@(cam.eye-q.mean(0))))(np.cross(q[2]-q[0],q[3]-q[1])))(np.array([rings[j][i],rings[j][(i+1)%k],rings[j+1][(i+1)%k],rings[j+1][i]]),(rings[j].mean(0)+rings[j+1].mean(0))/2)>0]
            if not qs: return None
            P4=[np.array([X[j][i],X[j][(i+1)%k],X[j+1][(i+1)%k],X[j+1][i]]) for j,i in qs]; sil=outline(P4); full=np.zeros(z.shape,"f4")
            for (j,i),p in zip(qs,P4): cv2.fillConvexPoly(full,np.rint(p*S/256-[x0,y0]).astype("i4"),float(1/np.mean([C[j][i,2],C[j+1][i,2],C[j][(i+1)%k,2],C[j+1][(i+1)%k,2]])))
            return ([("round",sil,None)],(x0,y0,x1,y1),full) if sil is not None else None
        full=np.zeros(z.shape,"f4"); Q=np.rint(np.clip(Q,-4000,4000)).astype("i4")
        for j in np.argsort(-D): cv2.fillConvexPoly(full,Q[j],float(1/D[j]))                 # far to near: what is left is the near surface
        for fn,xy,N in faces if soft=="^" else ():                        # an open end shows its rim plane, not the near wall
            m=np.zeros(z.shape,"u1"); cv2.fillPoly(m,[np.rint(xy*S/256-[x0,y0]).astype("i4")],1); full[(m>0)&(z>0)]=z[(m>0)&(z>0)]
        z=full
        if sil is None: return None
        faces=[("bar" if soft=="~" else "round",sil,None)]+(faces if soft=="^" else [])
    else:
        caps=faces; faces=[]
        for i in range(k):
            ix=[i,(i+1)%k]; run=[]; Ns=[]; parts=[]
            for j in range(last+1):
                q=np.array([rings[j][ix[0]],rings[j][ix[1]],rings[j+1][ix[1]],rings[j+1][ix[0]]]); N=normal((rings[j].mean(0)+rings[j+1].mean(0))/2,q)
                if N@(cam.eye-q.mean(0))<=0:
                    if run: parts.append((run,Ns)); run,Ns=[],[]
                    continue
                add(np.array([C[j][ix[0]],C[j][ix[1]],C[j+1][ix[1]],C[j+1][ix[0]]]),np.array([X[j][ix[0]],X[j][ix[1]],X[j+1][ix[1]],X[j+1][ix[0]]])); run.append(j); Ns.append(N)
            if run: parts.append((run,Ns))
            for h,(run,Ns) in enumerate(parts):
                xy=np.array([X[run[0]][ix[0]],X[run[0]][ix[1]],*[X[j+1][ix[1]] for j in run],*[X[j+1][ix[0]] for j in run[::-1]]]); N=np.mean(Ns,0); faces.append((f"side{i}"+(f"_{h}" if h else ""),xy,N/max(np.linalg.norm(N),1e-9)))
        faces+=caps
    return faces,(x0,y0,x1,y1),z
def paint_order(sol,own):
    """Back to front: compare only parts that overlap in the picture."""
    n=len(sol); front=[set() for _ in range(n)]; box=np.array([s[1] for s in sol]) if n else np.zeros((0,4)); avg=[1/max(s[2].max(),1e-9) for s in sol]
    for i in range(n):
        a=box[i]; J=np.flatnonzero((box[i+1:,0]<=a[2])&(box[i+1:,2]>=a[0])&(box[i+1:,1]<=a[3])&(box[i+1:,3]>=a[1]))+i+1
        for j in J:
            b=box[j]; x0,y0,x1,y1=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]); u=sol[i][2][y0-a[1]:y1-a[1]+1,x0-a[0]:x1-a[0]+1]; v=sol[j][2][y0-b[1]:y1-b[1]+1,x0-b[0]:x1-b[0]+1]; q=(u>0)&(v>0)
            if q.any(): d=(u[q]/v[q]-1).sum()-((.02 if sol[j][3] else .0025) if own[i]==own[j] else 0)*q.sum(); front[i].add(j) if d>0 else front[j].add(i)       # larger inverse depth is nearer
    order=[]; left=set(range(n)); need=[set(f) for f in front]; over=[[] for _ in range(n)]
    for i in range(n):
        for j in front[i]: over[j].append(i)
    ready=[i for i in left if not need[i]]
    while left:
        i=max(ready,key=lambda i:avg[i]) if ready else max(left,key=lambda i:(-len(need[i]),avg[i]))
        if i in ready: ready.remove(i)
        order.append(i); left.discard(i)
        for j in over[i]:
            need[j].discard(i)
            if j in left and not need[j] and j not in ready: ready.append(j)
    return order
def draw(items,cam,env,MATERIAL,LIGHT):
    """items: (name, rings, material, soft, owner). env: see settings.py."""
    g={"world":{"pivot":[128,128]}}; sf={}; depth=[1]; r=lambda c:np.round(np.asarray(c,float),1).tolist()
    def put(name,xy,tone,**k):
        if "grain" in k: k["grain"]=[*k["grain"][:3],max(k["grain"][3],1),*k["grain"][4:]]
        sf[name]={"parent":k.pop("parent","world"),"depth":depth[0],"outline":np.round(xy,3).ravel().tolist(),"tone":tone,**k}; depth[0]+=1
    full=[-1,-1,257,-1,257,257,-1,257]; full=np.array(full,float).reshape(-1,2); hz=cam.horizon; L=cam.world([[0,0,0]])[0]
    if env.get("wall") is not None:                                       # indoors: a wall standing at the back
        Z=env["depth"]; W=np.array(env["wall"],float); base=cam.px(cam.world([[0,0,Z]]))[0,1]; hz=float(np.clip(base,8,246)); put("wall",full,{"base":r(W),"across":r(-W*.10),"down":r(-W*.05)},grain=[1.0,2,0,3,4])
        if env.get("tiles"):
            t=env["tiles"]
            for i in range(-9,10):
                q=cam.poly(cam.world([[i*t-.7,0,Z],[i*t+.7,0,Z],[i*t+.7,300,Z],[i*t-.7,300,Z]]));  put(f"tile_v{i}",q,{"base":r(W*.88),"across":[0,0,0],"down":[0,0,0]}) if q is not None else None
            for i in range(1,11):
                q=cam.poly(cam.world([[-9*t,i*t,Z],[9*t,i*t,Z],[9*t,i*t+1.4,Z],[-9*t,i*t+1.4,Z]])); put(f"tile_h{i}",q,{"base":r(W*.88),"across":[0,0,0],"down":[0,0,0]}) if q is not None else None
    elif env.get("blank"): put("wall",full,{"base":[226,222,212],"across":[0,0,0],"down":[0,0,0]})
    else:
        top,low=(np.array(c,float) for c in env["sky"]); put("sky",full,{"base":r((top+low)/2),"across":[2,2,2],"down":r((low-top)*.5)})
        for i,(rgb,h,seed,wave) in enumerate(env.get("hills",())):        # far silhouettes on the horizon
            q=np.random.default_rng(seed); x=np.linspace(-2,258,27); y=sum(q.uniform(.4,1)*np.sin(x/256*np.pi*w+q.uniform(0,6.3)) for w in wave)/len(wave); put(f"hill_{i}",np.r_[np.c_[x,hz-h*(.62+.38*y)],[[258,hz+3],[-2,hz+3]]],{"base":r(rgb),"across":r(-np.array(rgb)*.06),"down":r(np.array(rgb)*.10)},grain=[5,1.2,0,2,seed])
    if not env.get("blank") and env.get("ground") is not None:
        rgb,gr=env["ground"]; rgb=np.array(rgb,float); put("floor",np.array([[-1,hz],[257,hz],[257,257],[-1,257]],float),{"base":r(rgb),"across":r(-rgb*.08),"down":r(rgb*.13)},light={},grain=list(gr))
        for i,(P,rgb,*gr) in enumerate(env.get("marks",())):
            V=np.array(P,float); q=cam.poly(cam.world(np.c_[V[:,0],np.full(len(V),.2 if len(V[0])<3 else 0),V[:,1]]))
            if q is not None: rgb=np.array(rgb,float); put(f"mark_{i}",q,{"base":r(rgb),"across":r(-rgb*.05),"down":r(rgb*.08)},grain=list(gr[0]) if gr else [1.5,1,0,2,3])
    sol=[]; keep=[]
    for it in items:
        s=solid([np.asarray(q,float) for q in it[1]],it[3],cam)
        if s: sol.append((*s,it[3]=="$")); keep.append(it)
    light=LIGHT@cam.rot; host={}
    for i in paint_order(sol,[it[4] for it in keep]):
        name,_,mat,soft,oi=keep[i]; base,gr=MATERIAL[mat]; base=np.array(base,float); g.setdefault(f"object_{oi}",{"parent":"world","pivot":[128,128]}); g[name]={"parent":f"object_{oi}","pivot":[128,128]}
        for fn,xy,N in sol[i][0]:
            xy=frame_clip(xy)
            if xy is None: continue
            if N is None:
                bar=soft=="~"; col=base*(.84 if bar else .9); lo,hi=xy.min(0),xy.max(0); w=hi-lo; on=0 if bar else 1
                put(f"{name}.{fn}",xy,{"base":r(col),"across":r(-col*.15*on),"down":r(-col*.22*on),"shine":r((14+.15*(255-col))*on)},parent=name,light={"shine":r([lo[0]+w[0]*.34,lo[1]+w[1]*.26,max(w[0]*.24,.4),max(w[1]*.22,.4)])},grain=[round(6*gr,2),.7,0,3,11+len(name)])
            else:
                k=.50+.62*max(0,N@light); col=np.clip(base*k,0,255); E,U=xy[1]-xy[0],xy[-1]-xy[0]; ang=np.degrees(np.arctan2(*(E if np.hypot(*E)>np.hypot(*U) else U)[::-1]))
                put(f"{name}.{fn}",xy,{"base":r(col),"across":r(col*.07),"down":r(-col*.1)},parent=name,grain=[round(6*gr,2),.7,round(float(ang),1),7 if gr>.85 else 1.2,11+len(name)])
    return {"units":"px at 256 square","groups":g,"surfaces":sf}
def shadow(sf,host,cam,lo,hi,y,key,dark=(-55,-48,-42)):
    """A soft dark patch where something touches what holds it."""
    if host not in sf: return
    c=cam.px([[(lo[0]+hi[0])/2+.02*(hi[0]-lo[0]),y,(lo[2]+hi[2])/2+.02*(hi[2]-lo[2])]])[0]; e=cam.px(np.array([[x,y,z] for x in (lo[0],hi[0]) for z in (lo[2],hi[2])])); r=np.ptp(e,axis=0)/2; s=sf[host]
    s.setdefault("light",{})[key]=np.round([*c,max(r[0]*.62,.5),max(r[1]*.75,.5)],2).tolist(); s["tone"][key]=list(dark)
