"""Learn relative object geometry from training captions and boxes."""
from plan import read,save
from motif import ALIASES
import numpy as np,re,math,zipfile,json
from collections import defaultdict

# This vocabulary names relations. No offsets, sizes or order are given by it.
verbs={
    'ride':r'rid(?:ing|es?)|rode|mounted on',
    'carry':r'hold(?:ing|s)?|carr(?:ying|ies)|held',
    'wear':r'wear(?:ing|s)?|wore',
    'eat':r'eat(?:ing|s)?|biting',
    'play':r'play(?:ing|s)? with|chasing',
    'under':r'under(?:neath)?|beneath|below',
    'over':r'above|over',
    'inside':r'in(?:side)?|within',
    'support':r'on(?: top of)?|atop',
    'beside':r'next to|beside|alongside|by',
    'front':r'in front of|behind'}
def relation(words):
    for k,pt in verbs.items():
        if re.search(r'\b(?:'+pt+r')\b',words.lower()):return k

def matcher(names):
    d={}
    for name in names:
        for alias in [name]+ALIASES.get(name,'').split():d[alias]=name
    choices='|'.join(re.escape(t) for t in sorted(d,key=lambda t:(-len(t),t)))
    pattern=re.compile(r'\b('+choices+r')(?:es|s)?\b')
    def find(s):
        return [(m.start(),m.end(),d[m[1]]) for m in pattern.finditer(s.lower())]
    return find

def fit():
    # One vote per image, phrase family and ordered class pair.
    with zipfile.ZipFile('anno.zip') as z:
        obj=json.load(z.open('annotations/instances_train2017.json'))
        names={r['id']:r['name'] for r in obj['categories']}
        find=matcher(names.values())
        boxes=defaultdict(dict)
        for item in obj['annotations']:
            if item['iscrowd'] or item['area']<256:continue
            x,y,w,h=item['bbox']
            if min(w,h)<8:continue
            row=boxes[item['image_id']]
            c=names[item['category_id']]
            if c not in row or item['area']>row[c][0]:
                row[c]=[item['area'],x+w/2,y+h/2,max(w,h)]
        del obj
        caps=json.load(z.open('annotations/captions_train2017.json'))['annotations']
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    exclude={norm(r['text']) for f in ['contrast','holdout','focus'] for r in read(f)}
    rows=defaultdict(list)
    seen=set()
    skip=0
    for cap in caps:
        text=cap['caption'].lower()
        if norm(text) in exclude:
            skip+=1;continue
        i=cap['image_id']
        words=find(text)
        for (_,a,u),(b,_,v) in zip(words,words[1:]):
            if u==v or u not in boxes[i] or v not in boxes[i]:continue
            if len(text[a:b].split())>6:continue
            k=relation(text[a:b])
            if not k or (i,k,u,v) in seen:continue
            seen.add((i,k,u,v))
            _,x,y,s=boxes[i][u]
            _,xx,yy,t=boxes[i][v]
            # Positive y points down. Horizontal distances fold left/right reflections.
            q=[abs(xx-x)/max(s,t),(yy-y)/max(s,t),math.log(t/s)]
            rows[k].append(q)
            rows[k+'|'+u+'|'+v].append(q)
    data={k:dict(n=len(v),median=np.median(v,axis=0).round(5).tolist())
          for k,v in sorted(rows.items()) if len(v)>=6}
    print(len(data),len(seen),skip)
    print({k:v for k,v in data.items() if '|' not in k})
    save('geometry',data)
    print('FITTED')

def place(p,link,stats):
    a,b=p['layers']
    k=relation(link)
    if k not in stats or p['relation']=='right' or 'left of' in link:return
    prior=stats[k];pair='|'.join([k,a['kind'],b['kind']])
    row=stats.get(pair)
    weight=row['n']/(row['n']+24) if row else 0.
    raw=np.array(prior['median'])
    if row:raw=(1-weight)*raw+weight*np.array(row['median'])
    dx,dy,size=raw
    r=np.exp(np.clip(size,-1.45,1.45))
    first,second=min(1.,1/r),min(1.,r)
    # Avoid losing the smaller layer behind the larger one. Keep subjects on the left.
    dx=float(np.clip(dx,.04,1.2));dy=float(np.clip(dy,-1.,1.))
    centers=np.array([[0.,0.],[dx,dy]])
    widths=np.array([first,second])[:,None]
    lo=(centers-widths*.5).min(0);hi=(centers+widths*.5).max(0)
    scale=.86/max(hi-lo)
    pos=(centers-.5*(lo+hi))*scale+[.50,.52]
    for j,q in enumerate([a,b]):
        q.update(x=round(float(pos[j,0]),6),y=round(float(pos[j,1]),6),
                 extent=round(float(scale*widths[j,0]),6))
    p['operator']=dict(token=k,phrase=link,base=prior['n'],pair=pair,n=row['n'] if row else 0,
                       weight=round(weight,5),params=raw.round(5).tolist(),order=[1,0] if r>1 else [0,1])
if __name__=='__main__':fit()