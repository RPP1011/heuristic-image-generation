"""Integrity checks and train-only split-half repeatability diagnostics."""
from round6.reciprocal.run import (fit, rank, shortlist, read, scales, ROOT, SPLITS,
    KEY, queries, manifest, geometry, reverse, distance)
import numpy as np
import json


def decode(model):
    c=model['centers'][0]
    if c[0]<0:c=reverse(c)
    return dict(angle_deg=float((np.degrees(np.arctan2(c[1],c[0]))+90)%180-90),
                separation=float(np.exp(c[2])),side_ratio=float(np.exp(c[3])),
                bandwidth=float(model['bandwidth']))


def assert_valid():
    with np.load(ROOT/'modes.npz') as f:
        model=dict(f)
    train=np.load(ROOT/'train_pool.npy')
    fresh=fit(train)
    for k in model:np.testing.assert_allclose(fresh[k],model[k],atol=1.e-9)
    np.testing.assert_array_equal(model['grid'],scales())
    with np.load(ROOT/'pairs.npz') as pairs,np.load(ROOT/'ranking.npz') as info:
        assert set(pairs.files)==set(SPLITS)
        for split in SPLITS:
            pool=np.load(ROOT/(split+'_pool.npy'))
            eligible,_=queries(split)
            assert set(pool[:,0])==set(eligible[:,0])
            assert np.isfinite(pool).all()
            assert (pool[:,3]>0).all() and (pool[:,6]>0).all()
            d=np.linalg.norm(pool[:,1:3]-pool[:,4:6],axis=1)
            assert (d>=(pool[:,3]+pool[:,6])/2).all()
            p,r=rank(model,pool)
            assert p.shape==(len(model['centers']),40,7)
            np.testing.assert_array_equal(p,pairs[split])
            np.testing.assert_allclose(r,info[split])
            for row,score in zip(p,r):
                n=np.count_nonzero(row[:,0]>=0)
                assert np.all(row[n:]==-1)
                assert (row[:n,0]<len(manifest()[split])).all()
                assert len(set(row[:n,0]))==n
                assert (np.diff(score[:n,1])<=0).all()
            g=geometry(pool)
            np.testing.assert_allclose(distance(g,model['centers']),
                                       distance(reverse(g),model['centers']))
        top=train[info['train'][0,:,0].astype(int)]
    for j in (0,len(train)//2,len(train)-1):
        b=train[j]
        photo=int(b[0])
        hits=shortlist(read('train',photo),b[1:4].astype(int),b[8],model['grid'])
        np.testing.assert_allclose(hits,train[train[:,0]==photo,1:],atol=2.e-5)
    return model,train,top


def overlap(box,proposals):
    if not len(proposals):return 0.
    c=box[:2]
    r=box[2]/2
    v=proposals[:,:2]
    s=proposals[:,2:]/2
    inter=np.prod(np.maximum(0,np.minimum(c+r,v+s)-np.maximum(c-r,v-s)),1)
    return np.max(inter/(box[2]**2+proposals[:,2]**2-inter))


def coverage(rows):
    b=np.load('round5/work/train_boxes.npy')
    with np.load('round5/context/train.npz') as f:ids=f['ids']
    counts=[]
    for j in rows:
        select=b[:,0]==j[0]
        p=b[select,1:]
        counts.append([overlap(j[4:7],p),overlap(j[4:7],p[ids[select]==KEY])])
    ov=np.asarray(counts)
    return dict(n=len(rows),missing_proposal_iou_half=int((ov[:,0]<.5).sum()),
                missing_104_iou_half=int((ov[:,1]<.5).sum()),
                dense_104_winner=int((rows[:,14]==KEY).sum()),
                reciprocal_first=int((rows[:,12:14].min(1)>0).sum()),
                median_hog=float(np.median(rows[:,10])),
                median_ncc=float(np.median(rows[:,11])))


def main():
    model,train,top=assert_valid()
    first=train[np.unique(train[:,0],return_index=True)[1]]
    doc=dict(mode=decode(model),top40=coverage(top),before_geometry=coverage(first))
    appearance=first[np.argsort(-first[:,7])[:len(top)]]
    doc['appearance_only_top40']=coverage(appearance)
    doc['same_pair_as_appearance_only_top40']=len(set(map(tuple,top[:,:7])) &
                                                  set(map(tuple,appearance[:,:7])))
    doc['reranked_partner']=len(set(map(tuple,top[:,:7]))-set(map(tuple,first[:,:7])))
    parts=np.array_split(np.random.default_rng(6317).permutation(first[:,0]),2)
    repeated=[]
    for half in parts:
        rows=first[np.isin(first[:,0],half)]
        mode=fit(rows)
        check=first[~np.isin(first[:,0],half)]
        ten=check[np.argsort(-check[:,7])[:len(check)//10]]
        dist=distance(geometry(ten),mode['centers'][:1]).ravel()**.5
        all_dist=distance(geometry(check),mode['centers'][:1]).ravel()**.5
        repeated.append(dict(test_n=len(check),
                             all_within_one_bandwidth=int((all_dist<=mode['bandwidth']).sum()),
                             fit_n=len(rows),mode=decode(mode),strong_test_n=len(ten),
                             within_one_bandwidth=int((dist<=mode['bandwidth']).sum())))
    doc['split_half']=repeated
    (ROOT/'checks.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps(doc,indent=2))
    print('Passed')


if __name__=='__main__':main()
