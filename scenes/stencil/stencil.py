"""A two-layer scene in which pose, contact, and appearance can be varied separately."""
from warp import *
from plan import tokens
from compose import prepare

@lru_cache(1)
def cases():return read('../tandem/model')
def intent(text):
    t=text.lower()
    if not re.search(r'\b(man|woman|person|girl|boy|player|skater|skateboarder|cyclist|rider|lady|guy|gentleman|adult|child|skier|surfer|biker)\b',t):return
    if re.search(r'\b(without|nobody|empty|no|not|two|three|four|group|many|several|pair)\b',t):return
    aliases={'bicycle':'bike','baseball bat':'bat','cell phone':'phone','couch':'sofa','motorcycle':'motorbike'}
    matches=[]
    for n,v in cases()['pairs'].items():
        if v['n']<5:continue
        m=re.search(r'\b(?:'+n+'|'+aliases.get(n,n)+r')s?\b',t)
        if m:matches.append((m.start(),-len(m.group()),n))
    if not matches:return
    tags=[k for k,r in cases()['patterns'].items() if re.search(r'\b(?:'+r+r')\b',t)]
    if re.search(r'\b(playing|swing|swinging|throws|throwing|tossed|hitting|catching|looking at|talking on|wearing)\b',t):tags.append('hand')
    role=next((k for k in ['ride','board','seat','hand'] if k in tags),None)
    if not role and any(k in tags for k in ['stand','side','walk']):role='side'
    if not role:return
    _,_,name=min(matches)
    if role=='ride' and name=='skateboard':role='board'
    return name,role

def layout(scene,strength):
    # Conserve person and prop dimensions across changes of placement.
    p,q=scene['layers']
    a,b=np.array(scene['contact'],float)
    scale=scene['scale']
    dx,dy=b[:2]-a[:2]
    if scene['role']=='side':strength=0.
    dx=dx*strength+(a[2]+scene['gap'])*(1-strength)
    dy=dy*strength+(a[3]-b[3])*(1-strength)
    L=min(0,dx);R=max(a[2],b[2]+dx)
    T=min(0,dy);B=max(a[3],b[3]+dy)
    for layer,x,y,w,h in [(p,0,0,*a[2:]),(q,dx,dy,*b[2:])]:
        xx=512+(x-.5*(L+R))*scale
        yy=530+(y-.5*(T+B))*scale
        if scene['flip']:xx=1024-xx-w*scale
        layer['rect']=[round(xx),round(yy),max(2,round(w*scale)),max(2,round(h*scale))]
    scene['strength']=strength

def build(db,atlas,wardrobe,text,seed,method='stencil',strength=1.):
    request=intent(text)
    if method=='straight' or request is None:
        scene=prepare(db,atlas,text,seed)
        scene.update(active=False,engine=method)
        return scene
    name,role=request
    group=cases()['pairs'][name]
    rng=np.random.default_rng(seed+5519)
    goal=role if role!='side' else max(['ride','board','seat','hand'],key=lambda k:group['support'].get(k,0))
    site={'ride':1,'seat':1,'board':2,'hand':0}[goal]
    def score(row):
        cost=.98*row['edge']+min(1.6,row['distance'][site])-.95*(goal in row['terms'])
        return cost-.26*rng.gumbel()
    r=min(group['rows'],key=score)
    standing=cases()['stand'][int(rng.integers(len(cases()['stand'])))]
    person=standing if role=='side' else r
    suit=int(rng.integers(len(wardrobe.samples)))
    flip=bool(rng.integers(2))
    human=dict(kind='person',person=person['person'],geometry=person['image'],suit=suit,
               source=wardrobe.samples[suit]['image'])
    A=wardrobe.shapes[str(human['person'])];B=wardrobe.shapes[str(r['object'])]
    a=np.array(A['box'],float);b=np.array(B['box'],float)
    if role=='side':
        # Match the training torso unit, independent of each image's pixel size.
        def unit(u):return frame(np.array(u['points']))[1]
        a[2:]*=unit(wardrobe.shapes[str(r['person'])])/unit(A)
        a[:2]=b[:2]
    q=select_texture(atlas,wardrobe.shapes[str(r['object'])],name,seed)
    q.update(kind=name,object=r['object'],geometry=r['image'])
    # Honor matched colors where the common planner found them.
    plan=make_program(db,text,seed)
    for p in [human,q]:
        p['tone']=next((v['tone'] for v in plan['layers'] if v['kind']==p['kind']),None)
    gap=.11*max(a[3],b[3])
    w=max(a[2]+gap+b[2],max(a[0]+a[2],b[0]+b[2])-min(a[0],b[0]))
    h=max(a[1]+a[3],b[1]+b[3])-min(a[1],b[1])
    scale=min(886/w,824/h)
    assert not ({r['image'],person['image']}&set(q['images']+[human['source']]))
    plan.update(active=True,engine=method,contact=[a.tolist(),b.tolist()],gap=float(gap),scale=float(scale),
                role=role,tags=r['terms'],distance=r['distance'],flip=flip,layers=[human,q])
    layout(plan,0. if method=='apart' else strength)
    return plan

def select_texture(atlas,a,name,seed):
    # Search across fitted views. Compare both possible orientations at low resolution.
    rng=np.random.default_rng(seed+1941)
    ratio=a['box'][2]/a['box'][3]
    m,s=silhouette(a)
    m=resize(m[3:4+round(a['box'][3]*s),3:4+round(a['box'][2]*s)],32)>.5
    options=[]
    for j,view in enumerate(atlas.db[name]):
        scores={}
        for i,row in view['samples'].items():
            n=resize(atlas.get(int(i))[1].astype('f'),32)>.5
            for flip in (False,True):
                z=n[:,::-1] if flip else n
                iou=(m&z).sum()/max(1,(m|z).sum())
                scores[int(i),flip]=iou-.45*abs(np.log(row['ratio']/ratio))+.1*row['quality']
        for pos,(u,v,reflect,aff) in enumerate(view['pairs']):
            images=[view['samples'][str(k)]['image'] for k in [u,v]]
            if a['image'] in images:continue
            for orientation in [False,True]:
                cost=scores[u,orientation]+scores[v,orientation!=reflect]+.15*aff+.15*rng.gumbel()
                options.append((cost,dict(view=j,donors=[u,v],images=images,reflect=reflect,flip_surface=orientation,slot=pos)))
    q=max(options,key=lambda x:x[0])[1]
    q['share']=round(float(rng.uniform(.39,.61)),4)
    return q
