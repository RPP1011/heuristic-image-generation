"""Exploratory fusion on training photos only. No labels enter fusion."""
from round6.parents import *
from collections import defaultdict
def main():
    data=pairs('train')
    scores=defaultdict(float);best={}
    for method in ('relations','reciprocal','recur'):
        for rank,p in enumerate(data[method][0],1):
            j=int(p[0])
            scores[j]+=1/(60+rank)
            if j not in best or rank<best[j][0]:best[j]=(rank,p)
    order=sorted(scores,key=lambda j:-scores[j])
    p=np.stack([best[j][1] for j in order[:40]])
    out=fit_parent('consensus0',p,6821)
    out['photos_multiple_lists']=sum(v>1/61 for v in scores.values())
    (R/'fusion.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
