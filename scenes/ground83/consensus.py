"""Re-rank visible surfaces by class evidence, independently of scene planning."""
from functools import lru_cache
import numpy as np
from plan import read,features
from enact import Enact
METHODS=['enact','shuffled','ranked','anchor','consensus']
@lru_cache(1)
def evidence():return read('support')

def rank(e,l,text,blocked,scramble):
    t=evidence()
    if str(l['donors'][0]) not in t:return
    views=e.lib.db[l['kind']]
    ids=sorted({int(k) for v in views for k in v['samples']})
    shuffled=np.random.default_rng(820163+ids[0]).permutation(ids)
    lookup={i:t[str(k if scramble else i)] for i,k in zip(ids,shuffled)}
    terms=sorted(set(sum(features(text),[])))
    prior=l['donors']
    old=np.mean(np.log(l['source_ratios']))
    rng=np.random.default_rng(l['grain_seed']+823671)
    best=-np.inf;result=None
    for j,v in enumerate(views):
        for a,b,flip,sim in v['pairs']:
            if a==b:continue
            sa,sb=[v['samples'][str(x)] for x in [a,b]]
            ia,ib=sa['image'],sb['image']
            if ia==ib or ia in blocked or ib in blocked:continue
            ratios=[sa['ratio'],sb['ratio']]
            strength=[lookup[x]['percentile'] for x in [a,b]]
            def match(i):
                cues=e.catalog['words'].get(str(i),{})
                return sum(cues.get(w,0) for w in terms)
            quality=e.catalog['quality']
            visual=(1.05*strength[0]+1.65*strength[1]+.7*min(strength)
                +.56*quality[str(a)]+.9*quality[str(b)])
            align=.29*sim-.50*abs(np.log(ratios[0]/ratios[1]))-.34*abs(np.mean(np.log(ratios))-old)
            caption=.30*min(4.,match(ib))+.14*min(4.,match(ia))
            score=visual+align+caption+.11*(j==l['view'])+.305*rng.gumbel()
            if score<=best:continue
            best=score
            trace=dict(previous=prior,mode='shuffled' if scramble else 'ranked',support=strength,
                actual=[t[str(x)]['percentile'] for x in (a,b)],visual=round(float(visual),5),
                match=round(float(caption),5),alignment=round(float(align),5),score=round(float(score),5))
            result=dict(view=j,donors=[a,b],images=[ia,ib],reflect=flip,source_ratios=ratios,selection=trace)
    if result is not None:l.update(result)

class Consensus(Enact):
    def __init__(self,method='consensus'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('enact')
        self.method82=method
        if method in ('ranked','shuffled','consensus'):evidence()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        m=p['method82']=self.method82
        reserved={i for a in p['layers'] if 'figure' in a for i in a['figure']['images']+[v['image'] for v in a['figure']['patterns']]}
        for l in p['layers']:
            if 'figure' in l:continue
            if m in ('ranked','shuffled','consensus'):
                rank(self,l,text,reserved,m=='shuffled')
                reserved.update(l['images'])
            if m in ('anchor','consensus'):
                op=l['fusion']
                op.update(rule='anchor',shape=round(.16+.3*(op['shape']-.38),6))
        return p
def engine(m):return Consensus(m)
