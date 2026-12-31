"""Exploratory subject filter. The decision sees only training statistics and text."""
from functools import lru_cache
from neighbors import corpus
from context import Context,additions
from motif import terms
import numpy as np

@lru_cache(4096)
def supports(word,name):
    d=corpus()
    c=next(i for i,s in d.labels.items() if s==name)
    j=d.index[word];l,h=d.cut[j:j+2]
    r=d.rows[l:h]
    count=int((d.objects[r,c]>0).sum())
    p=float(d.prior[c])
    probability=(count+12*p)/(len(r)+12)
    return dict(word=word,name=name,hits=count,examples=len(r),prior=round(p,6),
                probability=round(probability,6),gain=round((probability-p)/max(1e-5,1-p),6))

def decide(s,add):
    votes=[]
    for c in add:
        best=max((supports(w,c) for w in s['words']),key=lambda r:r['gain'])
        votes.append(best)
    return dict(evidence=votes,route='nouns' if votes and min(v['gain'] for v in votes)>=.35 else 'joint')

class Guard:
    def __init__(self):
        self.engines={m:Context(m) for m in ['joint','nouns']}
        self.lib=self.engines['joint'].lib
    def route(self,text):
        e=self.engines['nouns']
        named=[r['name'] for r in terms(e.lib.planner,e.rewrite(text)[0])[0] if r['word']]
        s=corpus().infer(text)
        return decide(s,additions(s,named,e.lib.db,text))
    def plan(self,text,seed):
        d=self.route(text)
        p=self.engines[d['route']].plan(text,seed)
        p['guard']=d
        return p
    def render(self,p):return self.engines[p['guard']['route']].render(p)

def audit():
    from plan import read,save,sha
    from stream import encode
    from report import interval
    e=Guard()
    result={}
    for g in ['fresh','natural']:
        ps=read('holdout' if g=='fresh' else g)
        routes=[e.route(q['text']) for q in ps]
        hashes=read(g+'_hashes')
        # CPU replay verifies every routed change. Scores are read only after routing.
        for q,d in zip(ps,routes):
            for j,seed in enumerate(q['seeds']):
                if d['route']=='joint':continue
                p=e.plan(q['text'],seed);k=f"{q['index']:02d}-{j}"
                assert p['guard']==d and sha(encode(e.render(p)))==hashes['nouns'][k][0]
        scores={(r['method'],r['key']):int(r['rank']==1) for r in read(g+'_scores')}
        ks=sorted(hashes['joint'])
        track=np.array([int(k[:2]) for k in ks])
        calc=lambda x:np.array([scores[m,k] for m,k in zip(x,ks)])
        use=calc([routes[i]['route'] for i in track])
        out=result[g]=dict(hits=int(use.sum()),selected=sum(q['route']=='nouns' for q in routes),decisions=routes)
        for m in ['joint','nouns']:
            out['minus_'+m]=interval(use-calc([m]*len(ks)),track,True,cut=len(ps)//2)
        print(g,out['selected'],out['hits'],out['minus_joint'])
    save('gate',result)
if __name__=='__main__':audit()
