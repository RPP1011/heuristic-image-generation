"""Verify a prediction from per-word and per-pair contributions. Inputs are cached hard IDs."""
import argparse
from context import HERE, D, METHODS, PAIR, XY, SITES, np, json, gather, get_sites, embed

def explain(image_id, method):
    pred=json.loads((HERE/'predictions.json').read_text())[str(image_id)][method]
    site=np.flatnonzero((XY==pred[:3]).all(1)).item()
    words=get_sites(gather([image_id]),np.array([0]),np.array([site]))[0]
    embeddings,_=embed()
    with np.load(HERE/'weights.npz') as fitted:
        i=METHODS.index(method)
        w=fitted['weights'][:,i]
        bias=float(fitted['intercept'][i])
        off=fitted['offset_yx'].tolist()
        assert np.array_equal(fitted['pair_order'],PAIR)
    local_weight=w[:D].reshape(25,56)
    observed=[embeddings[l][words[:,l]].astype('d') for l in range(2)]
    local=[];pairs=[]
    for j,(a,b) in enumerate(words):
        if SITES[site,j]==len(XY):
            assert a==b==-1
            continue
        local.append(dict(offset_yx=off[j],word=int(a),composition=int(b),
                          contribution=float(np.r_[observed[0][j],observed[1][j]]@local_weight[j])))
    for idx,(l,r,a,b) in enumerate(PAIR):
        if words[a,l]<0 or words[b,l]<0: continue
        dot=float(observed[l][a]@observed[l][b])
        pairs.append(dict(level=int(l),from_yx=off[a],to_yx=off[b],ids=[int(words[a,l]),int(words[b,l])],
                          agreement=dot,weight=float(w[D+idx]),contribution=float(dot*w[D+idx])))
    def total(rows):return sum(v['contribution'] for v in rows)
    summed=bias+total(local)+total(pairs)
    assert abs(summed-pred[3])<1e-6
    return dict(id=image_id,method=method,point=pred[:3],saved_score=pred[3],sum_of_terms=summed,
                intercept=bias,local_total=total(local),pair_total=total(pairs),
                words=sorted(local,key=lambda a:-abs(a['contribution'])),
                pairs=sorted(pairs,key=lambda a:-abs(a['contribution'])))
if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('image_id',type=int)
    args.add_argument('--method',choices=METHODS,default='primary')
    obj=args.parse_args()
    print(json.dumps(explain(obj.image_id,obj.method),indent=2))
