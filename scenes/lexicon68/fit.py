"""Discover visual terms by agreement with independent captions and instance labels."""
from pathlib import Path
import re,zipfile,json,math
from collections import Counter,defaultdict

def read(f):return json.loads(Path(f+'.json').read_text())
def save(f,v):Path(f+'.json').write_text(json.dumps(v,sort_keys=True,separators=(',',':'))+'\n')
def words(t):return re.findall('[a-z]+',t.lower())
def stem(w):
    if w.endswith('ies') and len(w)>4:return w[:-3]+'y'
    if w.endswith(('sses','ches','shes','xes')):return w[:-2]
    if w.endswith('s') and len(w)>3 and not w.endswith(('ss','us','is')):return w[:-1]
    return w
STOP=set('a an and the at to in from of on over under near by with or without for against many few one two three four five six seven eight some several no another group bunch this that there very small large big old young first other picture person photo people image view scene while along around through beside next behind front are is be were was looks has have had its it their his her them these those out as into above below tall top down up off side about between than black white red blue orange green brown yellow silver grey gray colorful dark light bright pink purple like what appears holding wearing'.split())
BOUND=set('in to under or on at of from and by for as next behind near with above below into over beside inside outside that who is are which was has have stands sits walks rides while against through along around between'.split())
def head(seq,j):
    # Learn the fraction of occurrences in a phrase-final position.
    return j+1==len(seq) or seq[j+1] in BOUND or seq[j+1].endswith('ing')
def train():
    with zipfile.ZipFile('anno.zip') as z:
        a=json.load(z.open('annotations/instances_train2017.json'))
        names={x['id']:x['name'] for x in a['categories']}
        size={x['id']:x['height']*x['width'] for x in a['images']}
        classes=defaultdict(set)
        for x in a['annotations']:
            if not x['iscrowd'] and x['area']>=.0025*size[x['image_id']]:
                classes[x['image_id']].add(names[x['category_id']])
        del a
        captions=defaultdict(list)
        for x in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            captions[x['image_id']].append(x['caption'])
    canonical={tuple(map(stem,c.split())):c for c in names.values()}
    prior=Counter();total=Counter();tally=defaultdict(Counter);pos=Counter()
    for i,ss in captions.items():
        ys=classes[i];prior.update(ys)
        seen=set();nominal=set();other=defaultdict(set);direct=defaultdict(set)
        for j,t in enumerate(ss):
            seq=words(t)
            norms=list(map(stem,seq))
            for u,w in enumerate(seq):
                for n in [1,2]:
                    if u+1<n:continue
                    a=tuple(norms[u+1-n:u+1])
                    if a in canonical:direct[canonical[a]].add(j)
                    if w in STOP or len(w)<3 or (n==2 and seq[u-1] in STOP):continue
                    key=' '.join(a)
                    seen.add(key);other[key].add(j)
                    if head(seq,u):nominal.add(key)
        total.update(seen);pos.update(nominal)
        for k in seen:
            d=tally[k]
            for y in ys:
                d[y]+=1
                if direct[y]-other[k]:d['@'+y]+=1
                # A canonical name in the same caption is evidence for context, not substitution.
                if direct[y]&other[k]:d['!'+y]+=1
    learned={}
    for k,n in total.items():
        if n<9:continue
        scores=[]
        for y,v in tally[k].items():
            if y[0] in '@!' or v<6:continue
            rate=(v+1.0)/(n+4)
            base=prior[y]/len(captions)
            alt=tally[k]['@'+y]
            same=tally[k]['!'+y]
            # Discount frequent co-objects. Prefer substitutions confirmed by another description.
            value=rate*(1-base)**.52*(1-.68*same/v)*(.67+.33*min(1.,alt/(.5*v)))
            scores.append((value,y,v,alt,same))
        if not scores:continue
        scores.sort(reverse=True)
        s,y,v,alt,same=scores[0]
        if s<.22:continue
        learned[k]=dict(kind=y,images=n,hits=v,other=alt,same=same,head=round(pos[k]/n,4),
            score=round(s,5),margin=round(s-(scores[1][0] if len(scores)>1 else 0),5))
    save('terms',learned)
    save('fit_stats',dict(images=len(captions),terms=len(learned),labels=dict(prior)))
    print('TERMS',len(learned))
if __name__=='__main__':train()
