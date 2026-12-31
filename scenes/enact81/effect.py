"""Localize changes without treating repeated seeds as independent prompts."""
from plan import read,save
from report import interval
from manifest import METHODS
import numpy as np

def main():
    out={}
    for g in ['fresh','natural','focus']:
        plans=read(g+'_enact')
        ps=read('holdout' if g=='fresh' else g)
        scores={(r['method'],r['key']):r for r in read(g+'_scores')}
        base=read(g+'_atelier')
        sets={k:[] for k in ('posture','other_action','edge','either','unaffected')}
        examples=[]
        for k,v in sorted(plans.items()):
            flag=v['changes']
            if 'actors' in flag:
                tokens={r['word'] for l in v['layers'] for r in l.get('figure',{}).get('action',{}).get('terms',[])}
                sets['posture' if tokens&{'standing','sitting'} else 'other_action'].append(k)
            if 'edge' in flag:sets['edge'].append(k)
            sets['either' if flag else 'unaffected'].append(k)
            if not flag:assert v['sha']==base[k]['sha']
            if flag:
                examples.append(dict(key=k,operations=flag,rank=[scores[m,k]['rank'] for m in ['atelier','enact','reference']]))
        s=out[g]={'changes':examples}
        for name,keys in sets.items():
            if not keys:continue
            ids=[int(k[:2])//(2 if g=='focus' else 1) for k in keys]
            r=s[name]=dict(n=len(keys),prompts=len(set(ids)))
            for m in METHODS:
                v=np.array([[int(scores[m,k]['rank']==1),scores[m,k]['align'],scores[m,k]['aesthetic']] for k in keys])
                if m=='atelier':control=v
                r[m]=dict(hit=int(v[:,0].sum()),delta={f:interval(v[:,j]-control[:,j],ids) for j,f in enumerate(['hit','alignment','aesthetic'])})
        print(g,[(n,r['n'],r['atelier']['hit'],r['enact']['hit']) for n,r in s.items() if n!='changes'])
    save('effect',out)
if __name__=='__main__':main()
