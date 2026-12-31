"""Pick discriminative drawings and fit their shape to a sample of related silhouettes."""
from vista import Vista
from functools import lru_cache
from plan import features
from mathops import distance,resize,outline,blur
import math,zipfile,base64,json,numpy as np
METHODS=['vista','intact','voted','contour','accent']

class Prior:
    def __init__(self):
        with zipfile.ZipFile('prior.zip') as z:
            d=json.loads(z.read('index.json'))
            self.masks=np.unpackbits(np.frombuffer(z.read('occupancy.bin'),np.uint8)).reshape(-1,64,64)
        self.examples=d['examples']
        self.records=d['drawings']

    def select(self,lib,catalog,p,blocked):
        if str(p['donors'][1]) not in self.records:return
        # Replay the previous ranker's candidates, local evidence and random sequence.
        rng=np.random.default_rng(p['grain_seed']+48711)
        terms=sorted(set(sum(features(p.get('scope','')),[])))
        best=None
        for i,view in enumerate(lib.db[p['kind']]):
            for l,r,flip,sim in view['pairs']:
                for a,b in [(l,r),(r,l)]:
                    noise=float(rng.gumbel())
                    sa,sb=(view['samples'][str(k)] for k in (a,b))
                    if sa['image'] in blocked or sb['image'] in blocked:continue
                    cues=catalog['words'][str(sb['image'])]
                    votes={t:cues[t] for t in terms if t in cues}
                    quality=catalog['quality'][str(b)]
                    score=.32*sim+quality+.25*(p['initial_view']==i)+.42*sum(votes.values())+.38*noise
                    data=self.records[str(b)]
                    score+=.92*data['score']+.20*self.records[str(a)]['score']
                    if best is None or score>best[0]:
                        best=score,dict(donors=[a,b],images=[sa['image'],sb['image']],reflect=flip,
                            view=i,source_ratios=[sa['ratio'],sb['ratio']],
                            evidence=dict(matches=votes,quality=quality,pair=sim,score=round(score,6)),
                            votes=data['votes'],gap=data['gap'],preference=data['score'])
        if best:p.update(best[1])

    def sample(self,p):
        r=self.records[str(p['donors'][1])]
        rng=np.random.default_rng(p['grain_seed']+677)
        # A convex mixture in signed-distance space, with a matching area quantile.
        weights=rng.dirichlet(np.linspace(2.8,.9,8))
        field=np.zeros((64,64),'f');area=aspect=0.;trace=[]
        for w,(index,flip) in zip(weights,r['neighbors']):
            m=self.masks[index]
            if flip:m=m[:,::-1]
            image,ann,ratio=self.examples[index]
            field+=float(w)*distance(m)
            aspect+=w*math.log(ratio)
            area+=w*m.mean()
            trace.append([image,ann,flip,round(float(w),7)])
        y=outline(blur(resize(field,192),.75),area)
        mask=np.packbits(y>0)
        ratio=math.exp(.68*aspect+.32*math.log(p['source_ratios'][1]))
        p['prototype']=dict(packed=base64.b64encode(mask.tobytes()).decode(),ratio=round(ratio,6),
                           area=round(float(area),6),sources=trace)
        p['pull']=1.

@lru_cache(1)
def prior():return Prior()

class Contour(Vista):
    def __init__(self,method='contour'):
        if method not in METHODS:raise ValueError(method)
        super().__init__()
        self.mode67=method
        if method not in ('vista','intact'):prior()

    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method67']=self.mode67
        if self.mode67=='vista':return p
        blocked=set(p.get('field',{}).get('images',[]))
        for q in p['layers']:blocked.update(q.get('figure',{}).get('images',[]))
        for q in p['layers']:
            if 'figure' in q:continue
            if self.mode67=='intact':
                q['unwarped']=True
                continue
            prior().select(self.lib,self.catalog,q,blocked)
            if self.mode67 in ('contour','accent') and str(q['donors'][1]) in prior().records:
                prior().sample(q)
                if self.mode67=='accent':q['detail']=1.
        return p
