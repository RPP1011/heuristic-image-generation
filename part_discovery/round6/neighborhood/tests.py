"""Check training membership, independence of masks, generation and replay."""
from round6.neighborhood.run import (ROOT,source,load,sample,context,OUTER,np,K,N,H,A,json)

def main():
    b=np.load('round5/work/train_boxes.npy')
    d=np.load('round5/context/train.npz')
    s=load()
    with np.load(ROOT/'samples.npz') as f:
        images=f['images']
        members=f['members']
    assert members.shape==(K,N)
    assert images.shape==(K,16,H,H) and images.dtype==np.uint8
    assert len(set(members[members>=0]))==(members>=0).sum()
    assert (d['ids'][members[members>=0]]==A).all()
    for j in members:
        k=j[j>=0]
        assert len(k)>=12 and len(np.unique(b[k,0]))==len(k)
    assert np.array_equal(images,sample(s))
    assert len(np.unique(images.reshape(K*16,-1),axis=0))==K*16
    assert not np.array_equal(images,sample(s,seed=170))
    print('Distinct photos within modes, disjoint windows and exact generated replay passed.')
    imgs,rows,photos,quality=source()
    for a in imgs[::23]:
        mod=a.copy();mod[~OUTER]=0
        np.testing.assert_array_equal(context(mod),context(a))
    print('Perturbing the resized anchor does not change the surrounding descriptors.')
    # Nearest-pixel distances against all eligible contexts. No retrieval in sample().
    x=imgs.reshape(len(imgs),-1).astype('f')/H
    y=images.reshape(-1,H*H).astype('f')/H
    d2=(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T
    assert d2.min()>0
    print('Nearest eligible window RMSE min, median, max',np.percentile(np.sqrt(d2.min(0)),[0,50,100]))
    print('Distinct training photos across modes',len(np.unique(b[members[members>=0],0])))
if __name__=='__main__':main()
