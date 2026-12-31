"""Measure changes in source reuse and the isolated detectability of selected surfaces."""
import numpy as np
from collections import Counter
from plan import read,save
from report import interval
from manifest import METHODS

def report():
    src=read('source_scores');support=read('support')
    out={};joint={}
    for m in METHODS[:-1]:
        obs=[];groups=[];ids=[];pairs=[];sames=[];repeat=[];captions=Counter()
        for g in ('fresh','natural'):
            plans=read(g+'_'+m)
            for k,p in sorted(plans.items()):
                for j,l in enumerate(p['layers']):
                    if 'figure' in l or str(l['donors'][0]) not in support:continue
                    a,b=map(str,l['donors'])
                    assert src[a][0]==src[b][0]==l['kind']
                    ids.extend([a,b]);pairs.append(tuple(sorted([a,b])))
                    sames.append((g,k,j))
                    groups.append(int(k[:2])+(96 if g=='natural' else 0))
                    obs.append([support[b]['percentile'],src[b][2]>=.5,src[a][2]>=.5,src[b][2]])
                    captions[l['kind']]+=1
                    if k.endswith('-0'):
                        other=plans[k[:-1]+'1']['layers']
                        peers=[x for x in other if x['kind']==l['kind']]
                        if len(peers)==1 and sum(x['kind']==l['kind'] for x in p['layers'])==1:
                            repeat.append(len(set(l['donors'])&set(peers[0]['donors'])))
        if m=='enact':base=sames
        assert sames==base
        v=joint[m]=np.array(obs)
        out[m]=dict(n=len(obs),classes=len(captions),distinct=len(set(ids)),distinct_pairs=len(set(pairs)),
            most_frequent=Counter(ids).most_common(4),comparison_layers=len(repeat),
            seed_overlap=round(float(np.mean(repeat))/2,6),same_pair=repeat.count(2),
            percentile=round(v[:,0].mean(),5),second=int(v[:,1].sum()),first=int(v[:,2].sum()),confidence=round(v[:,3].mean(),5))
    for a,b in [('consensus','enact'),('ranked','shuffled')]:
        out[a+'_minus_'+b]=interval(joint[a][:,1]-joint[b][:,1],groups)
    save('usage',out)
    print(out['enact'],out['consensus'],out['consensus_minus_enact'])
if __name__=='__main__':report()
