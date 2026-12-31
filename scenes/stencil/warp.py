"""Transfer front-facing garment textures using local limb coordinates and annotation silhouettes."""
from splice import *
from scenery import paint as background,finish

# Nose, shoulders, elbows, wrists, hips, knees, ankles. Add shoulder center, hip center and crown.
def frame(xy):
    q=np.array(xy,'f')
    base=(q[7]+q[8])*.5
    neck=(q[1]+q[2])*.5
    u=max(2.,float(np.linalg.norm(neck-base)))
    crown=q[0]+(q[0]-neck)*.49
    return np.vstack([q,neck,base,crown]),u
# Widths in torso lengths. Influence extends beyond the visible mask to cover cloth and hair.
BONES=[(14,13,.33),(13,15,.235),(1,3,.135),(3,5,.108),(2,4,.135),(4,6,.108),
       (7,9,.17),(9,11,.115),(8,10,.17),(10,12,.115)]
def invmap(target,source,dim=192):
    # Inverse similarity per segment. Blend source coordinates near joints.
    q,u=frame(target)
    r,v=frame(source)
    y,x=np.indices((dim,dim),dtype='f')
    best=np.full_like(x,1e5)
    m=np.zeros((dim,dim,2),'f');weight=np.zeros_like(x)
    for i,j,w in BONES:
        dx,dy=q[j]-q[i]
        sx,sy=r[j]-r[i]
        norm=np.hypot(dx,dy)
        if norm<1 or np.hypot(sx,sy)<1:continue
        a=x-q[i,0];b=y-q[i,1]
        t=(dx*a+dy*b)/(norm**2)
        cross=(dx*b-dy*a)/norm
        dist=(cross**2+((t-np.clip(t,0,1))*norm)**2)/(u*w)**2
        lateral=cross*v/(u*np.hypot(sx,sy))
        power=np.exp(-np.minimum(dist*2.45,40)).astype('f')
        # Prevent very small projected links stretching into long streaks.
        t=np.clip(t,-.42,1.45)
        m[:,:,0]+=power*(r[i,0]+sx*t-sy*lateral)
        m[:,:,1]+=power*(r[i,1]+sy*t+sx*lateral)
        weight+=power
        best=np.minimum(best,dist)
    return m/np.maximum(weight[:,:,None],1.e-22),best

def silhouette(a,n=192):
    x,y,w,h=a['box']
    s=(n-6.)/max(w,h)
    m=np.zeros((n,n),np.uint8)
    for ring in a['pieces']:
        pts=np.rint((np.array(ring).reshape(-1,2)-[x,y])*s+3).astype('i')
        cv.fillPoly(m,[pts],255,cv.LINE_AA)
    return m.astype('f')/255,s

def trim(pic,mask,a,s):
    w,h=a['box'][2:]
    box=np.s_[3:4+round(h*s),3:4+round(w*s)]
    return rgbbyte(pic[box]),mask[box]

class Wardrobe:
    def __init__(self):
        self.z=zipfile.ZipFile('fabric.zip')
        self.samples=json.loads(self.z.read('meta.json'))
        with zipfile.ZipFile('outlines.zip') as z:self.shapes=json.loads(z.read('outlines.json'))
    @lru_cache(64)
    def photo(self,index):
        img=self.z.read(str(self.samples[index]['image'])+'.webp')
        return cv.imdecode(np.frombuffer(img,np.uint8),cv.IMREAD_COLOR)
    def person(self,p,flat=False):
        a=self.shapes[str(p['person'])]
        m,s=silhouette(a)
        q=(np.array(a['points'])-a['box'][:2])*s+3
        uv,d=invmap(q,self.samples[p['suit']]['points'])
        rgb=warp(self.photo(p['suit']),uv).astype('f')
        if flat:rgb[:]=np.mean(rgb[m>.5],axis=0)
        if p.get('tone'):
            pts,u=frame(q)
            y,x=np.indices(m.shape)
            mask=np.clip((y-pts[13,1])/max(1,.21*u),0,1)*np.clip((pts[14,1]-y)/max(1,.24*u),0,1)
            rgb+=mask[:,:,None]*.5*(color(COLORS[p['tone']])-np.mean(rgb[m>.5],axis=0))
        return trim(rgb,m,a,s)

    def object(self,atlas,p,flat=False):
        a=self.shapes[str(p['object'])]
        m,s=silhouette(a)
        # Warp a two-donor Splice surface into the object's visible support.
        target=m[3:4+round(a['box'][3]*s),3:4+round(a['box'][2]*s)]
        raw,mask,_=synth(atlas,p,'straight')
        if p['flip_surface']:raw=raw[:,::-1];mask=mask[:,::-1]
        field=resize(target,192)
        coord=register(distance(field>.5),distance(mask>.5))
        out=warp(raw,coord)
        if flat:out[:]=np.mean(out[field>.5],axis=0)
        if p.get('tone'):
            lum=gray(out)
            out=.25*out+.75*(color(COLORS[p['tone']])+(lum-lum.mean())[:,:,None])
        return cv.resize(rgbbyte(out),target.shape[::-1]),target

def paste(canvas,rgb,mask,rect,flip):
    x,y,w,h=rect
    if flip:rgb=rgb[:,::-1];mask=mask[:,::-1]
    m=cv.resize(mask,(w,h),interpolation=cv.INTER_LINEAR)
    a=cv.resize(rgb,(w,h),interpolation=cv.INTER_CUBIC)
    bg=canvas[y:y+h,x:x+w]
    if bg.shape[:2]!=(h,w):raise ValueError(rect)
    bg[:]=rgbbyte(bg+(a.astype('f')-bg)*m[:,:,None])
def scene_image(atlas,wardrobe,scene,flat=False):
    if not scene.get('active'):return picture(atlas,scene,'straight')
    canvas,ink=background(scene)
    body,item=scene['layers']
    for layer in (item,body):
        x,y,w,h=layer['rect']
        if y+h>650:
            shade=canvas.copy()
            cv.ellipse(shade,(x+w//2,y+h),(max(4,w//2),max(4,w//24)),0,0,360,ink,-1,cv.LINE_AA)
            canvas=cv.addWeighted(canvas,.77,shade,.23,0)
    paste(canvas,*wardrobe.object(atlas,item,flat),item['rect'],scene['flip'])
    paste(canvas,*wardrobe.person(body,flat),body['rect'],scene['flip'])
    return finish(canvas,scene['seed'])
