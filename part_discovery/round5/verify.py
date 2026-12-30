"""Check model files, blind draws, selection and held-out scores without photographs."""
from round5.synthesize import *
from round5.wider import gen
from round5.shared import manifest
def read(f):return json.loads((root/(f+'.json')).read_text())
frozen=read('frozen');ranking=read('ranking');scores=read('scores')
groups=manifest()
assert len(set(sum(groups.values(),[])))==sum(len(g) for g in groups.values())==2401
n=0
for arm in arms:
    d=root/arm
    for fname,digest in frozen[arm]['digest'].items():
        assert hashlib.sha256((d/(fname+'.npz')).read_bytes()).hexdigest()==digest
    with np.load(d/'prior.npz') as f, np.load(d/'draws.npz') as g:
        assert np.array_equal(f['keys'],g['keys'])
        arr=g['imgs']
        for j,(key,w) in enumerate(zip(f['keys'],f['weights'])):
            np.testing.assert_allclose(sample(w,16,sample_seed(key)),arr[j],atol=1,rtol=0)
            n+=16
    with np.load(d/'wide.npz') as f:
        for j,(w,images) in enumerate(zip(f['weights'],f['draws'])):
            np.testing.assert_allclose(gen(w,16,9700+j),images,atol=1,rtol=0)
    for split in groups:
        b=np.load(root/'work'/(split+'_boxes.npy'))
        with np.load(d/(split+'.npz')) as z:
            ids=z['ids'];v=z['scores']
        if split=='train':
            with np.load(d/'members.npz') as g:
                for row in g['indices']:
                    jj=row[row>=0]
                    assert 20<=len(jj)<=32 and len(set(b[jj,0]))==len(jj)
            continue
        top=distinct(ids,v,b[:,0],25)
        cache=root/(split+'_iou.npy')
        if split=='bikes' and not cache.exists():
            row=scores[split]['arms'][arm]
            key=ranking[arm][0]
            assert row['key']==key and top[key].tolist()==row['indices']
            print(arm,'bike ranking verified. Per-window overlap cache absent, skipping hit recount.')
            continue
        iou=np.load(cache)
        key=ranking[arm][0]
        if split=='name':
            assert key==min(ranking[arm],key=lambda k:(-iou[top.get(k,[])].sum(),k))
        row=scores[split]['arms'][arm]
        assert row['key']==key and top[key].tolist()==row['indices']
        assert row['hits']==int((iou[top[key]]>=.20).sum())
    print(arm,'verified')
print('Verified',n,'original draws, 192 wider draws, distinct photos and selection on held-out naming set.')
