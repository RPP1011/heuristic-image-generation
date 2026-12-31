"""Infer phrases for anonymous region groups using captions of COCO train images only."""
from plan import *
from motif import ALIASES,NUM,COLORS
from math import log,sqrt
BAN=set('standing sitting hanging looking walking eating parked riding holding playing wearing large small red green black white blue yellow little young old big side next front back left right top bottom down up table room street middle background laying lying covered shown close open filled full across inside outside together near around other tall many two three behind several bunch group long use using under area man woman boy girl child person'.split())|set(NUM)|set(COLORS)
def words(t):
    return [root(v) for v in re.findall('[a-z]+',t.lower())]
def grams(t):
    w=words(t)
    return {v for v in w if v not in STOP and len(v)>2}|{a+' '+b for a,b in zip(w,w[1:]) if a not in STOP and b not in STOP and len(a)>1 and len(b)>1}
def fit():
    members=read('membership')
    subset={i for a in members.values() for i in a}
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/captions_train2017.json'))
    texts=defaultdict(list)
    for a in data['annotations']:texts[a['image_id']].append(a['caption'])
    counts=Counter();docs={}
    for i,rows in texts.items():
        words=Counter(term for t in rows for term in grams(t))
        counts.update(words.keys())
        if i in subset:docs[i]=words
    blocked={root(v) for v in set(read('selected'))|{w for row in ALIASES.values() for w in row.split()}}
    raw={};best=defaultdict(list)
    for c,group in members.items():
        sample=[docs[i] for i in group if i in docs]
        n=len(sample)
        hist=Counter();repeat=Counter()
        for row in sample:
            hist.update(row.keys());repeat.update({k:min(3,v) for k,v in row.items()})
        options=[]
        for term,num in hist.items():
            if term in blocked or term in BAN or term.split()[-1] in BAN or num<max(3,n*.035):continue
            if term.split()[0] in NUM or term.split()[0] in COLORS:continue
            rate=(num+.5)/(n+5)
            lift=log(rate*(len(texts)+20)/(counts[term]+2))
            if lift<1.65:continue
            score=sqrt(rate)*lift*(1+.30*(repeat[term]/num-1))*sqrt(num/(num+6))
            options.append([round(score,5),term,num,counts[term]])
        top=sorted(options,reverse=True)[:6]
        raw[c]=dict(n=n,top=top)
        if not top:continue
        for score,t,k,d in top:
            if score>=max(1.10,top[0][0]*.7):best[t].append((score,c))
    result={}
    for word,poss in sorted(best.items()):
        poss.sort(reverse=True)
        if len(poss)>1 and poss[0][0]<1.1*poss[1][0]:continue
        result[word]=poss[0][1]
    save('evidence',raw);save('inferred',result)
    print(len(result),'phrases',len(set(result.values())),'groups')
if __name__=='__main__':fit()
