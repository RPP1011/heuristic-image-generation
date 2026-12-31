"""Compose named, locally deformable materials and transfer a learned lighting rule."""
from shader import *
from alloy import Alloy
from gesture import draw,prop_layer
from scenery import paint,finish
from stage import layer
import io,zipfile,json,re,hashlib
from collections import defaultdict
METHODS=['joint','extend','neutral','flat','glaze']
RGB=dict(red='dc3332',green='389b57',blue='185dd8',yellow='ffcd20',brown='94542d',orange='fd8419',
         purple='943cc3',pink='ff69ab',white='eeeeeb',black='292432',grey='888d92',gray='888d92')
NUM=dict(one=1,two=2,three=3,four=4,five=5,six=6)
# Avoid grammatical homographs and visual scene words used primarily as context.
IGNORE=set('a the an and of on in under for by as at to with no is be his her it their against over through up off out from before after first second third one two three four five six left right top middle side back view front open old new kind brown red blue orange light bright smile green long large small round square play standing sitting holding walking working hair high face eye name man woman girl boy people person kid child day time season game sports sign street road water food city town world place country sky room ground photo picture painting image art cartoon shadow written white black group set park wood wall stick space floor hand pair move drawing way bank down cover style showing look glass words line pile along outside behind beside home show next these this between drink object travel pattern skin item part point'.lower().split())
def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
@lru_cache(1)
def archive():return zipfile.ZipFile('materials.zip')
@lru_cache(1)
def index():return json.loads(archive().read('index.json'))
@lru_cache(5)
def model(group):
    n=json.loads(archive().read('groups.json')).index(group)
    return [np.load(io.BytesIO(archive().read(f'{n}-{i}.npy')),allow_pickle=False) for i in range(10)]

@lru_cache(1)
def vocab():
    rows=defaultdict(list)
    for label,r in index().items():
        phrase=norm(label)
        rows[phrase].append((0,label))
        for key in r['words']:
            k=norm(key)
            if len(k)<3 or k in RGB:continue
            head=phrase.endswith(' '+k)
            rows[k].append((1 if head else 2,label))
    out={}
    for k,choices in rows.items():
        if k in IGNORE or not k:continue
        a=sorted(set(choices),key=lambda x:(x[0],len(x[1]),x[1]))
        rank,label=a[0]
        if rank==2 and len(a)>1:continue
        if rank==1 and len([v for v in a if v[0]==1])>1:
            # Prefer standalone keyword matches to arbitrary compound subtypes.
            simple=[v for v in a if v[0]==2 and len(norm(v[1]).split())==1]
            if len(simple)==1:label=simple[0][1];rank=2
            else:continue
        out[k]=(label,('label','head','keyword')[rank])
    return out

def scan(text):
    table=vocab();words=norm(text).split()
    out=[];i=0
    while i<len(words):
        for n in range(min(4,len(words)-i),0,-1):
            phrase=' '.join(words[i:i+n])
            if n==1 and phrase in RGB and i+1<len(words):continue
            variants=[phrase]
            if phrase.endswith('s'):variants.append(phrase[:-1])
            if phrase.endswith('es'):variants.append(phrase[:-2])
            if phrase.endswith('ies'):variants.append(phrase[:-3]+'y')
            key=next((v for v in variants if v in table),None)
            if key is None:continue
            name,via=table[key]
            prefix=[]
            for token in words[max(0,i-4):i][::-1]:
                if token in ['and','with','of','on','or','next','in','a','the']:break
                prefix.append(token)
            tone=next((t for t in prefix if t in RGB),None)
            number=next((NUM.get(t,int(t) if t.isdigit() else 1) for t in prefix if t in NUM or t.isdigit()),2 if key!=phrase else 1)
            out.append(dict(word=phrase,material=name,via=via,start=i,end=i+n,count=min(6,max(1,number)),tone=tone))
            i+=n;break
        else:i+=1
    return out

@lru_cache(150)
def swatch(name):
    r=index()[name]
    im=cv.imdecode(np.frombuffer(archive().read(r['id']+'.png'),np.uint8),cv.IMREAD_UNCHANGED)
    return im
@lru_cache(150)
def lighting(name):
    im=swatch(name)
    m=im[:,:,3]>0
    delta=np.zeros((N,N,3),'f')
    delta[m]=predict(features(im)[m],model(index()[name]['group']))
    return cv.GaussianBlur(delta,(0,0),1.15)

def surface(q):
    im=swatch(q['material'])
    rgb=im[:,:,:3].astype('f')
    alpha=im[:,:,3].astype('f')/255
    if q['tone']:
        color=np.array(list(bytes.fromhex(RGB[q['tone']]))[::-1],'f')
        lum=cv.cvtColor(rgb,cv.COLOR_BGR2GRAY)
        shade=lum-np.median(lum[alpha>.5])
        w=(.93-.66*np.clip((57-lum)/46,0,1))[:,:,None]
        rgb=rgb*(1-w)+(color+shade[:,:,None]*.52)*w
    if q['gain']:rgb+=q['gain']*lighting(q['material'])
    # Smooth random displacement with bounded control point offsets.
    uv=np.indices((N,N),dtype='f')[::-1].transpose(1,2,0)
    field=cv.resize(np.array(q['control'],'f'),(N,N),interpolation=cv.INTER_CUBIC)
    sample=lambda x:cv.remap(x,uv+field,None,cv.INTER_LINEAR)
    pic=sample(np.clip(rgb,0,255)*alpha[:,:,None]);mask=sample(alpha)
    y,x=np.where(mask>.15)
    sl=np.s_[max(0,y.min()-1):y.max()+2,max(0,x.min()-1):x.max()+2]
    mask=mask[sl];pic=pic[sl]
    if q['mirror']:mask=mask[:,::-1];pic=pic[:,::-1]
    h,w=mask.shape
    d=1024*q['extent']/max(h,w)
    shape=(max(1,round(w*d)),max(1,round(h*d)))
    mask=np.clip(cv.resize(mask,shape,interpolation=cv.INTER_CUBIC),0,1)
    pic=cv.resize(pic,shape,interpolation=cv.INTER_CUBIC)
    pic=np.clip(pic/np.maximum(.01,mask[:,:,None]),0,255)
    return pic,mask,round(1024*q['x']-shape[0]/2),round(1024*q['y']-shape[1]/2)

def layout(text,layers,seed):
    n=len(layers)
    rng=np.random.default_rng(seed+7501)
    cols=n if n<4 else 2 if n==4 else 3
    rows=(n+cols-1)//cols
    vertical=n==2 and re.search(r'\b(above|below|underneath|under|over)\b',text,re.I)
    reverse=n==2 and re.search(r'\b(right of|below|underneath|under)\b',text,re.I)
    for j,q in enumerate(layers):
        i=n-1-j if reverse else j
        y,x=divmod(i,cols)
        x=.5+(x-(min(cols,n-y*cols)-1)/2)*.93/cols
        y=.5+(y-(rows-1)/2)*.88/rows
        if vertical:x,y=y,x
        q.update(x=round(x+rng.uniform(-.018,.018),6),y=round(y+.026+rng.uniform(-.025,.025),6),
                 extent=round(min(.72,.84/cols)*rng.uniform(.91,1.04),6))
    return layers

def compose(p,lib):
    if not p.get('active'):return draw(lib,p)
    bg,ink=paint(p)
    for q in p['layers']:
        if 'material' in q:
            pic,m,x,y=surface(q)
            q['alpha71']=hashlib.sha256(m.tobytes()).hexdigest()
        else:pic,m,x,y=prop_layer(lib,q)
        h,w=m.shape
        shadow=bg.copy()
        cv.ellipse(shadow,(round(x+w/2),y+h+6),(max(6,round(w*.42)),max(3,round(h*.037))),0,0,360,ink,-1,cv.LINE_AA)
        bg=cv.addWeighted(shadow,.21,bg,.79,0)
        layer(bg,pic,m,x,y)
    return finish(bg,p['seed'])

class Glaze(Alloy):
    def __init__(self,method='glaze'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('joint')
        self.method75=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        mode=p['method75']=self.method75
        if mode=='joint':return p
        p['scan']=hits=scan(text)
        if not hits or any('figure' in q for q in p['layers']):return p
        old=[l for l in p['layers'] if l['word']]
        words=norm(text).split()
        def pos(l):
            raw=l['kind'] if l['kind'].startswith('region') else l['word']
            names=[raw]
            if raw.startswith('region') and raw[6:].isdigit():
                names.extend(json.loads(Path('names.json').read_text()).get(raw[6:],[]))
            for name in names:
                s=norm(name).split()
                for j in range(len(words)):
                    cand=' '.join(words[j:j+len(s)])
                    if cand in (' '.join(s),' '.join(s)+'s',' '.join(s)+'es'):return j
            return 999
        merged=[]
        rng=np.random.default_rng(seed+7521)
        for hit in hits:
            matched=[l for l in old if hit['start']<=pos(l)<hit['end']]
            if mode=='extend' and matched:continue
            for l in matched:old.remove(l)
            for _ in range(hit['count']):
                q=dict(hit,kind=hit['material'],images=[],donors=[],gain=0. if mode=='flat' else 1.,
                  mirror=bool(rng.integers(2)),control=rng.uniform(-3.6,3.6,(4,4,2)).round(4).tolist())
                if mode=='neutral':q['tone']=None
                merged.append((hit['start'],q))
        if not merged:return p
        merged.extend((pos(l),l) for l in old)
        layers=[q for _,q in sorted(merged,key=lambda r:r[0])[:6]]
        if not any('material' in q for q in layers):return p
        p['active']=True
        p['layers']=layout(text,layers,seed)
        p.pop('operator',None);p.pop('framing',None)
        return p
    def render(self,p):return compose(p,self.lib)
