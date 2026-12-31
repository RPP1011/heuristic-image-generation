"""Learn a tabulated phrase score on the 80 old classes. New word labels are never read."""
from plan import *
from name import grams,words
from motif import NUM,COLORS,ALIASES
from bisect import bisect_right

# Foreground nouns often end a noun phrase, repeat across captions of a picture
# and become easier to mention when more of the annotated object is visible.
BOUNDS=dict(mention=[.03,.08,.18,.33,.55,.77],lift=[1.4,2.3,3.1,4,5,6.5],
            repeat=[1.12,1.3,1.6,2,2.5,3.5],end=[.18,.38,.58,.77,.9],
            leading=[.08,.22,.4,.6,.8],plural=[.02,.12,.35,.65],
            prominence=[-.12,0,.07,.18,.3,.4],length=[1.5])
END=STOP|set('next beside outside inside standing sits sit sitting standing laying lying walking eating looking running riding holding parked wearing over underneath across under behind below between surrounded covered along while filled during which facing'.split())
def samples():
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/captions_train2017.json'))
    rows=defaultdict(list)
    for a in data['annotations']:rows[a['image_id']].append(a['caption'])
    del data
    hist=Counter();docs={};finish=Counter();first=Counter();amount=Counter();multiple=Counter()
    for i,caps in rows.items():
        d=Counter()
        for text in caps:
            raw=re.findall('[a-z]+',text.lower());w=[root(t) for t in raw]
            terms=grams(text);d.update(terms)
            for j,token in enumerate(w):
                for t in ([token] if not j else [token,w[j-1]+' '+token]):
                    if t not in terms:continue
                    amount[t]+=1
                    if j+1==len(w) or w[j+1] in END:finish[t]+=1
                    if j<=3:first[t]+=1
                    if raw[j].endswith('s') and raw[j]!=token:multiple[t]+=1
        docs[i]=d;hist.update(d.keys())
    return docs,hist,finish,first,amount,multiple

def masks(archive,key,groups=None):
    with zipfile.ZipFile(archive) as z:data=json.load(z.open(key))
    size={v['id']:v['width']*v['height'] for v in data['images']}
    labels={} if groups is not None else {str(v['id']):v['name'] for v in data['categories']}
    bag=defaultdict(dict)
    for a in data['annotations']:
        c=str(a['category_id']);i=a['image_id']
        if groups is not None and c not in groups:continue
        if a.get('iscrowd'):continue
        bag[c][i]=max(bag[c].get(i,0),a['area']/size[i])
    return labels,bag
def candidates(group,data):
    docs,hist,finish,first,amount,multiple=data
    ids=sorted(group.keys()&docs.keys(),key=lambda i:(group[i],i))
    n=len(ids)
    seen=Counter();prom=Counter();repeat=Counter()
    for rank,i in enumerate(ids):
        q=(rank+.5)/n-.5
        d=docs[i];seen.update(d.keys());repeat.update(d)
        for t in d:prom[t]+=q
    options=[]
    for t,k in seen.items():
        if k<max(3,n*.012) or t in NUM or t in COLORS:continue
        if t.split()[0] in NUM or t.split()[0] in COLORS:continue
        freq=(k+.5)/(n+5)
        lift=math.log(freq*(len(docs)+20)/(hist[t]+2))
        if lift<.8:continue
        v=dict(mention=freq,lift=lift,repeat=repeat[t]/k,
               end=finish[t]/amount[t],leading=first[t]/amount[t],plural=multiple[t]/amount[t],
               prominence=prom[t]/k,length=len(t.split()))
        preliminary=math.sqrt(freq)*lift*(.65+.35*v['repeat'])*math.sqrt(k/(k+6))
        options.append((preliminary,t,k,v))
    return sorted(options,reverse=True)[:22]
def fit(old,data):
    labels,bag=old
    rng=random.Random(18825)
    batches=[]
    for c,name in sorted(labels.items()):
        target={' '.join(words(t)) for t in [name]+ALIASES.get(name,'').split()}
        ids=sorted(bag[c]);rng.shuffle(ids)
        for n in sorted({min(len(ids),n) for n in [18,65,225,850,len(ids)]}):
            options=candidates({i:bag[c][i] for i in ids[:n]},data)
            batches.append([(t in target,v) for _,t,_,v in options])
    tables={}
    for field,levels in BOUNDS.items():
        counts=[[2]*(len(levels)+1) for _ in range(2)]
        for group in batches:
            for y,v in group:counts[int(y)][bisect_right(levels,v[field])]+=1
        no,yes=counts
        tables[field]=[round(math.log((y/sum(yes))/(x/sum(no))),5) for x,y in zip(no,yes)]
    # Pick a specificity-oriented threshold using the old classes only.
    ranked=[]
    for group in batches:
        scores=sorted([(score(v,tables),y) for y,v in group],reverse=True)
        for s,y in scores:
            if s>=scores[0][0]-1.6:ranked.append((s,y))
    metrics=[]
    truth=sum(y for g in batches for y,_ in g)
    for h in range(-24,57):
        picks=[y for s,y in ranked if s>=h/4]
        metrics.append((sum(picks)*1.36/(max(1,len(picks))+.36*truth),h/4,len(picks),sum(picks)))
    _,threshold,count,correct=max(metrics)
    return dict(tables=tables,edges=BOUNDS,threshold=threshold,old_candidates=sum(map(len,batches)),
                old_true=truth,old_fit_selected=count,old_fit_correct=correct)
def score(v,table):
    return round(sum(table[f][bisect_right(b,v[f])] for f,b in BOUNDS.items()),5)
def main():
    data=samples()
    old=masks('anno.zip','annotations/instances_train2017.json')
    blocked={root(v) for w in set(old[0].values())|{a for s in ALIASES.values() for a in s.split()} for v in [w,w+'s',w+'es']}
    model=fit(old,data)
    save('table',model)
    print('threshold',model['threshold'],model['old_fit_correct'],model['old_fit_selected'],flush=True)
    del old
    _,bag=masks('lvis.zip','lvis_v1_train.json',set(read('choices')))
    paths=defaultdict(list);trace={}
    for c,group in bag.items():
        ranked=sorted([(score(v,model['tables']),t,k,v) for _,t,k,v in candidates(group,data)
                         if t not in blocked and t.split()[-1] not in blocked],reverse=True)
        trace[c]=[dict(phrase=t,score=s,documents=k,features={f:round(x,5) for f,x in v.items()}) for s,t,k,v in ranked[:3]]
        for s,t,k,v in ranked[:3]:
            if s>=max(model['threshold'],ranked[0][0]-1.6):paths[t].append((s,c))
    result={}
    for t,rows in paths.items():
        rows.sort(reverse=True)
        if len(rows)==1 or rows[0][0]-rows[1][0]>.45:result[t]=rows[0][1]
    save('learned',result);save('shortlist',trace)
    print(len(result),len(set(result.values())),'LINKED')
if __name__=='__main__':main()
