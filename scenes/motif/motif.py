"""Text and a seed -> editable drawing program -> pixels. This module reads only motif.zip."""
from pathlib import Path
import zipfile,base64,zlib,hashlib,math,re,json,copy
from functools import lru_cache
from mathops import *
from plan import tokens,features
def model(path='motif.zip'):
    with zipfile.ZipFile(path) as z:return json.loads(z.read('motif.json'))
ALIASES={'person':'man woman boy girl lady gentleman kid child people men women children player skier rider surfer baby adult guy pedestrian athlete',
 'airplane':'plane jet aircraft airliner','bicycle':'bike', 'motorcycle':'motorbike','couch':'sofa','tv':'television','dining table':'table',
 'sports ball':'ball','tennis racket':'racket racquet','cell phone':'phone cellphone smartphone','hot dog':'hotdog','donut':'doughnut',
 'potted plant':'plant','refrigerator':'fridge','hair drier':'hairdryer','traffic light':'stoplight','cow':'cattle','boat':'ship sailboat canoe','car':'automobile taxi sedan','bird':'seagull duck eagle pigeon parrot','dog':'puppy','cat':'kitten'}
COLORS={'red':'ce403b','blue':'3273b4','green':'4f9265','orange':'ef872a','yellow':'f8c34e','white':'f7f3dc','black':'282537',
        'gray':'909a9a','grey':'909a9a','pink':'ee8396','brown':'94603f','purple':'8553a1','gold':'d89d35','silver':'a8b3b8','teal':'24828a'}
NUM=dict(zip('one two three four five six seven eight nine ten several many pair'.split(),[1,2,3,4,5,6,7,8,9,10,3,4,2]))
def color(s):return np.array(list(bytes.fromhex(s))[::-1],dtype='f')
def terms(model,text):
    terms=[]
    low=text.lower()
    for name in model['classes']:
        for key in [name]+ALIASES.get(name,'').split():
            for m in re.finditer(r'\b'+re.escape(key)+r'(?:s|es)?\b',low):
                terms.append((m.start(),-len(m.group()),m.end(),name,m.group()))
    explicit=[];end=-1
    for a,_,b,name,raw in sorted(terms):
        if a<end:continue
        prefix=re.findall('[a-z0-9]+',low[max(0,end):a])[-4:]
        end=b
        if any(w in ['without','no','neither'] for w in prefix):continue
        tone=next((w for w in reversed(prefix[-3:]) if w in COLORS),None)
        count=next((int(w) if w.isnumeric() else NUM[w] for w in reversed(prefix) if w in NUM or (w.isnumeric() and len(w)==1)),None)
        plural=raw in ['men','women','children','people','cattle'] or (raw.endswith('s') and raw!=name and not raw.endswith('ss'))
        if count is None and any(t['name']==name for t in explicit):continue
        explicit.append(dict(name=name,word=raw,tone=tone,count=max(1,min(6,count or (2 if plural else 1)))))
    evidence={}
    for k in sum(features(text),[]):
        for w,c in model['lex'].get(k,[]):
            evidence[c]=evidence.get(c,0)+w
    top=sorted(evidence.items(),key=lambda t:(-t[1],t[0]))[:5]
    if not explicit and top and top[0][1]>=.58:
        explicit=[dict(name=top[0][0],word=None,count=1,tone=None)]
    return explicit[:5],top
def theme(text):
    cues={'coast':'sea beach coast water ocean waves lake river harbor fishing surf sail swimming boat shore',
          'snow':'snow ski winter ice mountain snowboard',
          'home':'indoors house kitchen bathroom bedroom furniture bed living room chair sofa table hotel restaurant library office interior',
          'town':'building city urban street bus town car train traffic sidewalk parking tower window road downtown',
          'field':'grass meadow field forest wildlife wild tree hill outdoor pasture farm garden park tree wood',
          'sky':'sky cloud space moon plane flying airplane sunset'}
    words=tokens(text)
    counts={k:sum(w in v.split() for w in words) for k,v in cues.items()}
    return max(counts,key=counts.get) if max(counts.values()) else 'paper'
def choose_mode(modes,words,rng):
    scores=[]
    for row in modes:
        score=.37*np.log(row['mass'])+sum(np.log1p(row['terms'].get(w,0))*.54 for w in set_order(words))
        scores.append(score+rng.gumbel())
    return int(np.argmax(scores))
def set_order(words):return sorted(set(words))
def make_program(db,text,seed):
    names,support=terms(db,text)
    anchors=[(r,i) for r in names for i in range(r['count'])][:9]
    n=len(anchors);rng=np.random.default_rng(seed)
    low=text.lower()
    theme_name=theme(text)
    relation='group'
    if n==2:
        if re.search(r'\b(above|below|under|over|beneath)\b|on top of',low):
            relation='below' if re.search(r'\b(below|under|beneath)\b',low) else 'above'
        elif re.search(r'\bright of\b',low):relation='right'
        else:relation='left'
    layers=[]
    for j,(term,rep) in enumerate(anchors):
        name=term['name'];q=db['geometry'][name];view=choose_mode(db['classes'][name],tokens(text),rng)
        mode=db['classes'][name][view]
        z=np.clip(rng.standard_normal(3),-1.7,1.7)
        u=np.clip(rng.standard_normal(3),-1.7,1.7)
        # Bound the linear influence of every registered appearance example.
        a=np.array(mode['coeff'])@u
        f=min(1.,(.40-1/len(a))/max(1e-6,a.max()),(.97/len(a))/max(1e-6,-a.min()))
        u*=f
        w=1/len(a)+f*a
        jitter=np.clip(rng.normal(size=3),-2,2)
        prior=max(q[1][2:])
        if n==1:
            extent=np.clip(.59+.28*prior+.04*jitter[2],.54,.84)
            x=.48+.2*(q[1][0]-.5)+jitter[0]*.045
            y=.52+.36*(q[1][1]-.5)+jitter[1]*.036
        elif relation in ['above','below']:
            x=.5+.04*jitter[0]
            y=.285+.43*(j if relation=='above' else 1-j)
            extent=.39+.025*jitter[2]
        else:
            cols=2 if n in (2,4) else 3
            rows=(n+cols-1)//cols
            r,c=divmod(j,cols)
            count=min(cols,n-r*cols)
            c=1-c if relation=='right' else c
            pitch=.93/cols
            x=.5+(c-(count-1)/2)*pitch+.012*jitter[0]
            y=.56+(r-(rows-1)/2)*(.83/rows)+.02*jitter[1]
            extent=min(.82/rows,.92/cols)*np.clip(.82+.32*prior+.034*jitter[2],.74,1.06)
        layer=dict(kind=name,view=view,word=term['word'],tone=term['tone'],shape=z.round(6).tolist(),surface=u.round(6).tolist(),
                   weights=w.round(6).tolist(),x=round(float(x),6),y=round(float(y),6),extent=round(float(extent),6),
                   mirror=bool(rng.integers(0,2)),turn=round(float(rng.normal(0,2)),4))
        layers.append(layer)
    return dict(text=text,seed=seed,setting=theme_name,night=bool(re.search(r'\b(night|midnight|evening|moon)\b',low)),
                relation=relation,support=support,layers=layers)
def delta(row,key,values,dims,factor):
    a=np.frombuffer(zlib.decompress(base64.b64decode(row[key])),np.int8).astype('f').reshape(4,-1)
    return (np.array([1,*values],dtype='f')@a).reshape(dims)/factor
def object_grid(row,p):
    N=96
    z=np.array([1,*p['shape']])
    area=np.dot(z,row['coverage'])
    ratio=np.exp(np.clip(np.dot(z,row['aspect']),-2,2))
    origin=delta(row,'shape',[0,0,0],(N,N),8.)
    target=delta(row,'shape',z[1:],(N,N),8.)
    mask=outline(target,area)
    # Map the learned texture frame to the sampled boundary.
    flow=register(distance(mask),distance(outline(origin,row['coverage'][0])))
    t=delta(row,'surface',p['surface'],(-1,),1.)
    l=t[:N*N].reshape(N,N)
    lab=np.dstack([l,resize(t[N*N:].reshape(24,24,2),N)])
    return mask,warp(lab,flow),ratio

def draw_object(db,layer,ink,style):
    p=copy.deepcopy(layer)
    if style=='mean':
        p.update(shape=[0,0,0],surface=[0,0,0])
    row=db['classes'][p['kind']][p['view']]
    mask,lab,ratio=object_grid(row,p)
    d=max(16,round(p['extent']*1024))
    w=max(14,round(d*min(ratio,1)))
    h=max(14,round(d*min(1/ratio,1)))
    c=lab.copy()
    l=c[:,:,0]
    interior=l[mask>0]
    center=np.median(interior)
    scale=52/max(13,np.std(interior))
    value=np.clip(138+center*.31+(l-center)*scale+(l-blur(l,1.7))*.85,18,238)
    value=blur(value.astype('f'),.52)
    c[:,:,0]=value-128
    c[:,:,1:]*=1.36
    a=cv.cvtColor(rgbbyte(c+128),cv.COLOR_Lab2BGR).astype('f')
    if p['tone']:
        base=color(COLORS[p['tone']])
        a=np.clip(base[None,None,:]*(.48+value[:,:,None]/255.)+np.maximum(0,value[:,:,None]-170)*.61+np.minimum(0,value[:,:,None]-104)*.55,0,255)
    elif style!='continuous':
        a=a*.85+.15*(np.array(ink)[None,None,:]+value[:,:,None]*.71)
    if style=='flat':
        a[:]=np.mean(a[mask>0],axis=0)
    a=cv.resize(a.astype('f'),(w,h),interpolation=cv.INTER_CUBIC)
    field=cv.resize(mask,(w,h),interpolation=cv.INTER_CUBIC)
    if style not in ['continuous','flat']:
        # Limited print palette and internal keylines at strong lightness transitions.
        a=np.round(a/22)*22
        ridges=cv.Canny(rgbbyte(value),76,146)
        texture=cv.resize(ridges,(w,h),interpolation=cv.INTER_LINEAR).astype('f')/255
        a=a*(1-.44*texture[:,:,None])+.44*texture[:,:,None]*np.array(ink)[None,None,:]
    if p['mirror']:a=a[:,::-1];field=field[:,::-1]
    pad=round(d*.1)+8
    a=cv.copyMakeBorder(rgbbyte(a),pad,pad,pad,pad,cv.BORDER_REPLICATE)
    field=cv.copyMakeBorder(field,pad,pad,pad,pad,cv.BORDER_CONSTANT,value=-12)
    rot=cv.getRotationMatrix2D(((w+2*pad)/2,(h+2*pad)/2),p['turn'],1)
    a=cv.warpAffine(a,rot,(w+2*pad,h+2*pad))
    field=cv.warpAffine(field,rot,(w+2*pad,h+2*pad),borderValue=-12)
    binary=(field>0).astype('uint8')
    pen=max(2,int(d*.006))
    edge=cv.dilate(binary,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pen+1,2*pen+1)))
    a[binary==0]=ink
    matte=blur(edge.astype('f'),.82)
    return a,matte
def render(db,program,style='motif',isolated=False,paint_object=draw_object):
    from scenery import paint,finish
    canvas,ink=paint(program)
    if isolated:canvas[:]=232
    for p in program['layers']:
        a,m=paint_object(db,p,ink,style)
        H,W=m.shape
        x=round(p['x']*1024-W/2);y=round(p['y']*1024-H/2)
        if not isolated and program['setting']!='sky':
            at=(round(p['x']*1024),round(p['y']*1024+H*.39))
            shadow=canvas.copy()
            cv.ellipse(shadow,at,(max(12,int(W*.38)),max(4,int(H*.036))),0,0,360,ink,-1,cv.LINE_AA)
            canvas=cv.addWeighted(shadow,.27,canvas,.73,0)
        x0=max(0,x);y0=max(0,y);x1=min(1024,x+W);y1=min(1024,y+H)
        if x1<=x0 or y1<=y0:continue
        s=np.s_[y0-y:y1-y,x0-x:x1-x]
        bg=canvas[y0:y1,x0:x1]
        alpha=m[s][:,:,None]
        bg[:]=rgbbyte(bg*(1-alpha)+a[s]*alpha)
    return finish(canvas,program['seed'])
