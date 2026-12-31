"""Train a caption index and select three different visual sources from text alone."""
import re,math,hashlib,json,zipfile,random
from pathlib import Path
from collections import Counter,defaultdict
def read(f):return json.loads(Path(f+'.json').read_text())
def save(f,x):Path(f+'.json').write_text(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n')
def sha(b):return hashlib.sha256(b).hexdigest()
STOP=set('a an the in to on of for or with and from this that as is are at by there here it be has have its into near out was his her their some very looks look like photo image photograph picture showing view shows scene'.split())
# Only linguistic normalization. No prompt or category lookups.
ROOT=dict(men='man',women='woman',children='child',mice='mouse',feet='foot',people='person',bicycles='bicycle',bike='bicycle',bikes='bicycle',aircraft='airplane',plane='airplane',planes='airplane',tv='television')
def root(w):
    if w in ROOT:return ROOT[w]
    if w.endswith('ies') and len(w)>4:return w[:-3]+'y'
    if w.endswith(('sses','ches','shes','xes')):return w[:-2]
    if w.endswith('s') and not w.endswith(('ss','us','is')) and len(w)>3:return w[:-1]
    return w
def tokens(t):
    return [root(w) for w in re.findall('[a-z0-9]+',t.lower()) if w not in STOP and len(w)>1]
def features(t):
    words=tokens(t)
    return sorted(set(words)),sorted(set(a+' '+b for a,b in zip(words,words[1:])))
def train():
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/captions_train2017.json'))
    rows={r['id']:dict(image=r['id'],flickr=r['flickr_url'],license=r['license'],size=[r['width'],r['height']],texts=[])
          for r in data['images'] if r['license'] in (4,5) and min(r['width'],r['height'])>=300}
    for c in data['annotations']:
        if c['image_id'] in rows:rows[c['image_id']]['texts'].append(c['caption'].strip())
    reject=re.compile(r'\b(naked|nude|nudity|nudes|topless|unclothed|porn|lingerie)\b',re.I)
    return [r for i,r in sorted(rows.items()) if r['texts'] and not reject.search(' '.join(r['texts']))]
class Index:
    def __init__(self,rows):
        self.rows={r['image']:r for r in rows}
        self.index=defaultdict(list)
        self.size={}
        for i,r in self.rows.items():
            counter=Counter()
            for t in r['texts']:
                words,pairs=features(t)
                counter.update(words+pairs)
            self.size[i]=sum(' ' not in k for k in counter)
            for k,n in counter.items():self.index[k].append((i,n))
    def rank(self,t,phrases=True,limit=40):
        words,pairs=features(t)
        gains=defaultdict(dict)
        total=len(self.rows)
        for k in words+(pairs if phrases else []):
            hits=self.index.get(k,[])
            idf=min(6.0,math.log((total+1)/(len(hits)+1)))
            for i,n in hits:
                gains[i][k]=idf*(.65+.35*math.sqrt(n))*(1.55 if ' ' in k else 1)
        if not gains:
            # No matched term. Use a deterministic neutral fallback pool, flagged in the trace.
            gains={i:{} for i in sorted(self.rows,key=lambda i:sha(str(i).encode()))[:limit]}
        def score(i):
            g=gains[i]
            base=sum(g.values())/(.85+.15*self.size[i]/16)
            if not phrases:return base
            best=max(sum(g.get(k,0) for k in set(tokens(c))) for c in self.rows[i]['texts'])
            return base+.55*best
        result=[]
        for i,s in sorted(((i,score(i)) for i in gains),key=lambda a:(-a[1],a[0]))[:limit]:
            result.append(dict(image=i,score=round(s,5),matches=sorted(gains[i])))
        return result
    def slate(self,text):
        return {m:self.rank(text,m=='phrase') for m in ('bag','phrase')}
def choose(slate,seed):
    rng=random.Random(seed)
    # Ranking noise is shared by rank position across policies.
    choices=[]
    for j,r in enumerate(slate[:6]):
        u=max(1.e-12,rng.random())
        choices.append((r['score']/max(.01,slate[0]['score'])-.038*j-.09*math.log(-math.log(u)),j))
    return [slate[j] for _,j in sorted(choices,reverse=True)[:3]]
if __name__=='__main__':
    rows=train()
    save('bank',rows)
    index=Index(rows)
    print(len(rows),'training images',len(index.index),'terms',sha(Path('bank.json').read_bytes()))
    P=read('holdout')
    assert not set(index.rows)&{r.get('image') for r in P}
    assert not {c.lower() for r in rows for c in r['texts']}&{p['text'].lower() for p in P}
    save('slates',[index.slate(p['text']) for p in P])
