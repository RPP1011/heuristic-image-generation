"""After fitting, verify distinct-source retrieval, inference and cache order."""
from round5.graph.run import ROOT,K,data,load,assign,descriptors,unit
import numpy as np

def main():
    s=load()
    assert s['centers'].shape==(K,300)
    np.testing.assert_allclose(np.linalg.norm(s['centers'],axis=1),1,atol=1e-6)
    with np.load(ROOT/'support.npz') as f:
        anchors=f['anchors']
        near=f['neighbors']
        assert len(set(anchors))==K and near.shape==(K,32)
        imgs,b=data('train')
        photos=np.column_stack([b[anchors,0],b[near,0]])
        assert (np.diff(np.sort(photos,axis=1),axis=1)>0).all()
        assert set(anchors).isdisjoint(near.ravel())
        p=descriptors(imgs[anchors[:10]])
        q=descriptors(imgs[near[:10].reshape(-1)]).reshape(10,32,300)
        np.testing.assert_allclose((p*q.mean(1)).sum(1),f['consensus'][:10],atol=2e-6)
    print('All seeds have 32 distinct cross-photo neighbors. Consensus replay passed.')
    for split in ['train','name','cars','bikes']:
        imgs,b=data(split)
        with np.load(ROOT/(split+'.npz')) as f:
            ids,scores=f['ids'],f['scores']
        assert ids.shape==scores.shape==(len(imgs),)
        assert ids.dtype.kind=='i' and min(ids)>=0 and max(ids)<K
        assert np.isfinite(scores).all() and np.abs(scores).max()<1.00001
        indices=np.linspace(0,len(imgs)-1,137,dtype=int)
        k,v=assign(s,imgs[indices])
        np.testing.assert_array_equal(k,ids[indices])
        np.testing.assert_allclose(v,scores[indices],atol=3e-6)
        print(split,'replayed dispersed rows and checked full cache')
    for n in [0,1,1025]:
        ids,sc=assign(s,np.zeros((n,40,40),'uint8'))
        assert len(ids)==len(sc)==n and np.isfinite(sc).all()
    print('Blank and empty batches passed.')
if __name__=='__main__':main()
