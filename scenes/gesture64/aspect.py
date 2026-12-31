"""Follow-up to Bundle. Choose a compatible object view without rotating upright things."""
from bundle import Bundle
from gesture import fit_contact
from plan import features
import math,numpy as np

class Aspect(Bundle):
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['arm']='aspect'
        used={i for q in p['layers'] if 'figure' in q for i in q['figure']['images']}
        for q in p['layers']:
            r=q.get('figure',{})
            if 'partner' not in r:continue
            item=p['layers'][r['partner']]
            item.pop('quarter',None);r.pop('quarter',None)
            ratio=self.ratios.get(str(r['images'][0]),{}).get(item['kind'])
            if ratio:
                terms=set(sum(features(item.get('scope','')),[]))
                rng=np.random.default_rng(item['grain_seed']+48711)
                best=None
                for i,v in enumerate(self.lib.db[item['kind']]):
                    for l,b,flip,sim in v['pairs']:
                        for left,right in ((l,b),(b,l)):
                            sa,sb=[v['samples'][str(k)] for k in (left,right)]
                            noise=float(rng.gumbel())
                            if sa['image'] in used or sb['image'] in used:continue
                            cues=self.catalog['words'][str(sb['image'])]
                            votes={t:cues[t] for t in sorted(terms) if t in cues}
                            quality=self.catalog['quality'][str(right)]
                            logratio=.65*math.log(sa['ratio'])+.35*math.log(sb['ratio'])
                            error=abs(logratio-math.log(ratio))
                            score=.32*sim+quality+.25*(item['view']==i)+.42*sum(votes.values())+.38*noise-2.3*error
                            if best is None or score>best[0]:
                                best=(score,dict(donors=[left,right],images=[sa['image'],sb['image']],reflect=flip,
                                    view=i,source_ratios=[sa['ratio'],sb['ratio']],evidence=dict(matches=votes,
                                    quality=quality,pair=sim,score=round(score,5),log_error=round(error,4))))
                if best:
                    r['view_change']=item['donors']!=best[1]['donors']
                    r['aspect']=ratio
                    item.update(best[1])
            if 'ik' in r:r['xy']=r.pop('ik')['rest']
            fit_contact(self.lib,r,item,1.)
        return p