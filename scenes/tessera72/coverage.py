"""Disaggregate retrieval and target recall using program structure fixed before scoring."""
import numpy as np
from report import interval
from plan import save,read
from manifest import METHODS
def group(g):
    logs=read(g+'_tessera')
    scores={(r['method'],r['key']):int(r['rank']==1) for r in read(g+'_scores')}
    boxes=read(g+'_boxes')
    keys=sorted(logs)
    def level(k):
        q=logs[k]['layers']
        if not q:return 'empty'
        sizes=[len(l['tree']['shape']) for l in q if 'tree' in l]
        return 'people' if not sizes else 'regional' if max(sizes)==5 else 'small'
    out={}
    for name in ['regional','small','people','empty']:
        ks=[k for k in keys if level(k)==name]
        if not ks:continue
        cluster=np.array([int(k[:2]) for k in ks])
        hit={m:np.array([scores[m,k] for k in ks]) for m in METHODS}
        out[name]=dict(n=len(ks),hits={m:int(v.sum()) for m,v in hit.items()},
          tessera_minus={m:interval(hit['tessera']-v,cluster,True,48 if g=='fresh' else 24) for m,v in hit.items() if m!='tessera'})
    targets=[(k,c) for k in keys for c in boxes.get('tessera/'+k,{}) if c!='person' and
             any(q['kind']==c and len(q.get('tree',{}).get('shape',[]))==5 for q in logs[k]['layers'])]
    x={m:np.array([int(boxes[m+'/'+k][c][0]>=.5) for k,c in targets]) for m in METHODS}
    out['targets']=dict(n=len(targets),counts={m:int(v.sum()) for m,v in x.items()},
       tessera_minus={m:interval(x['tessera']-v,np.array([int(k[:2]) for k,c in targets]),g=='natural',24) for m,v in x.items() if m!='tessera'})
    return out
if __name__=='__main__':save('coverage',{g:group(g) for g in ['natural','fresh']})
