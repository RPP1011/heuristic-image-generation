"""Plan once, bind a prop to an articulated actor, replay different relations."""
from vista import Vista
from gesture import prop_layer,atlas,two_bone,unit,figure
from scenery import paint,finish
from stage import layer
from plan import read,sha
from functools import lru_cache
import re,cv2 as cv,numpy as np

METHODS=['vista','neutral','anchor','attach']
RELATIONS=['head','hand','beside']
VERBS=re.compile(r'\b(?:(standing beside|standing next to|beside|next to)|(wearing|wears|wore)|(holding|holds|held|carrying|carries|gripping|catching|swinging|wielding))\b',re.I)

@lru_cache(1)
def bank():return read('anchors')

def active(p):
    if len(p['layers'])!=2:return
    a,q=p['layers']
    if 'figure' not in a or 'figure' in q:return
    return a,q

def head_center(r):
    xy=np.array(r['xy'])
    s=r['scale']
    neck=xy[1:3].mean(0)
    v=xy[0]-neck
    return neck+unit(v)*np.clip(np.linalg.norm(v),.27*s,.48*s)-[r['face']*.047*s,0.]

@lru_cache(1)
def upright():
    # Prefer upright, separated limbs. No action phrase or prop category enters this score.
    db=atlas();z=db.xy
    feet=z[:,11:13,1]
    cost=(abs(z[:,0,0])+.8*abs(z[:,0,1]+1.4)+abs(z[:,1,1]-z[:,2,1])+
          .6*abs(feet.mean(1)-1.65)+abs(feet[:,0]-feet[:,1])+
          abs(abs(z[:,11,0]-z[:,12,0])-.55)+.45*abs(z[:,5,1]+.24)+
          .55*abs(z[:,6,1]+.24)+.04*(13-np.array([x[1] for x in db.poses])))
    return np.argsort(cost)[:256]

def pose(p,a,q):
    db=atlas();z=db.xy
    excluded=set(a['images']+q['images']+p.get('field',{}).get('images',[]))
    rng=np.random.default_rng(p['seed']+690019)
    ix=next(k for k in rng.permutation(upright()) if db.poses[k][0] not in excluded)
    xy=z[ix].copy()
    j=int(np.argmax(abs(xy[1:3,0])))
    sign=1 if xy[1+j,0]>0 else -1
    # Extend one arm in both conditions. Preserve both segment lengths.
    xy[3+j],xy[5+j]=two_bone(xy[1+j]*100,xy[3+j]*100,xy[5+j]*100,np.array([sign*105.,-51.]))
    xy[[3+j,5+j]]/=100
    h=xy[:,1].max()-xy[:,1].min()
    s=float(min(221,705/max(h,1)))
    xy*=s;xy+=[512-sign*106,878-xy[:,1].max()]
    r=a['figure']
    r.update(xy=xy.round(5).tolist(),scale=round(s,5),face=sign,images=[db.poses[ix][0]],mix=0.,
             constraint=None,matches=[])
    for key in ['partner','ik']:r.pop(key,None)
    a.update(x=round(float((xy[:,0].min()+xy[:,0].max())/2048),6),
             y=round(float((xy[:,1].min()+xy[:,1].max())/2048),6),extent=round((h+.55)*s/1024,6))
    return j

def recipe(kind):
    head=bank().get(kind+'|head')
    hand=bank().get(kind+'|hand')
    wearable=bool(head and head['n']>2*(hand or {}).get('n',0) and head['q'][1][2]<-.07)
    source=(head if wearable else hand)
    return dict(head=head,hand=hand,wearable=wearable,scale=source['q'][1][0] if source else .6)

def position(lib,p,relation):
    a,q=active(p)
    op=p['attachment'];j=op['arm'];r=a['figure'];s=r['scale'];sign=r['face']
    xy=np.array(r['xy']);wrist=xy[5+j]
    center=head_center(r)
    learn=p['method69']=='attach'
    model=op['model']
    local=model.get(relation) if learn else None
    rec=local['q'][1] if local else None
    q.update(x=.5,y=.5)
    im,m,left,top=prop_layer(lib,q)
    iy,ix=np.where(m>.5)
    h,w=m.shape
    dx=ix-w/2;dy=iy-h/2
    if relation=='head':
        goal=center+[0,np.clip(rec[2] if rec else -.22,-.34,-.17)*s]
        if learn:
            # Seat the lower central band on the hairline without covering the eye.
            middle=dy[abs(dx)<.10*s]
            if len(middle):
                seat=np.percentile(middle,88)
                goal[1]=min(goal[1],center[1]-.045*s-seat)
                goal[1]=max(goal[1],center[1]-.17*s-seat)
        target=center
    elif relation=='hand':
        target=wrist
        if learn:
            gx=(rec[3] if rec else .35)*np.ptp(ix)*(-sign)
            gy=(rec[4] if rec else -.08)*np.ptp(iy)
            n=np.argmin((dx-gx)**2+(dy-gy)**2)
            goal=wrist-[dx[n],dy[n]]
        else:goal=wrist.copy()
    elif relation=='beside':
        target=np.array([512+sign*280,xy[:,1].max()+.13*s])
        goal=target-[0,dy.max()]
    elif relation=='neutral':
        goal=target=np.array([512+sign*260,512.])
    else:raise ValueError(relation)
    goal=np.clip(goal,[20-dx.min(),20-dy.min()],[1004-dx.max(),1004-dy.max()])
    q.update(x=round(float(goal[0]/1024),7),y=round(float(goal[1]/1024),7))
    xx=ix+round(q['x']*1024-w/2);yy=iy+round(q['y']*1024-h/2)
    def gap(point):return round(float(np.hypot(xx-point[0],yy-point[1]).min()),3)
    op.update(relation=relation,head=center.round(3).tolist(),wrist=wrist.round(3).tolist(),
              head_gap=gap(center),wrist_gap=gap(wrist),target=target.round(3).tolist(),
              bounds=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
              digest=sha(im.tobytes()+m.tobytes()))
    return p

def draw(lib,p):
    if 'attachment' not in p:
        from gesture import draw as original
        return original(lib,p)
    a,q=active(p);r=a['figure'];op=p['attachment'];role=op['relation']
    im,m,x,y=prop_layer(lib,q);bg,ink=paint(p)
    xy=np.array(r['xy']);u=xy[11:13].mean(0)
    shadow=bg.copy()
    cv.ellipse(shadow,(round(u[0]),round(xy[:,1].max()+r['scale']*.13)),(round(.74*r['scale']),12),0,0,360,ink,-1)
    if role=='beside':cv.ellipse(shadow,(round(q['x']*1024),op['bounds'][3]),(max(12,round(q['extent']*350)),8),0,0,360,ink,-1)
    bg=cv.addWeighted(shadow,.26,bg,.74,0)
    figure(bg,r)
    layer(bg,im,m,x,y)
    if role=='hand':figure(bg,r,op['arm'])
    return finish(bg,p['seed'])

class Attach(Vista):
    def __init__(self,method='attach'):
        if method not in METHODS:raise ValueError(method)
        super().__init__()
        self.mode69=method
    def plan(self,text,seed):
        def original():
            p=Vista.plan(self,text,seed)
            p['method69']=self.mode69
            return p
        if self.mode69=='vista':return original()
        action=VERBS.search(text)
        if not action:return original()
        canonical=text[:action.start()]+'with'+text[action.end():]
        p=Vista.plan(self,canonical,seed)
        if not active(p):return original()
        a,q=active(p)
        if not q['word'] or not a['word']:return original()
        # Require the relation between the actor and object in the normalized query.
        if not a.get('span') or not q.get('span') or not re.search(r'\bwith\b',p['query'][a['span'][1]:q['span'][0]],re.I):
            return original()
        role='head' if action[2] else 'hand' if action[3] else 'beside'
        model=recipe(q['kind'])
        if role=='head' and not model['wearable']:return original()
        arm=pose(p,a,q)
        size=np.clip(model['scale'],.46,1.32) if self.mode69=='attach' else .68
        q['extent']=round(float(size*a['figure']['scale']/1024),7)
        p.update(text=text,method69=self.mode69,attachment=dict(canonical=canonical,arm=arm,
                  verb=action[0],requested=role,model=model))
        p.pop('operator',None)
        return position(self.lib,p,'neutral' if self.mode69=='neutral' else role)
    def render(self,p):return draw(self.lib,p)
