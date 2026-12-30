"""Multi-output ridge regression on binary caption words. No photographs."""
import numpy as np
import json,zipfile
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer

GROUPS=dict(
    sky='sky-other-merged',trees='tree-merged flower',mountain='mountain-merged rock-merged',
    city='building-other-merged house roof bridge',water='sea water-other river',
    grass='grass-merged playingfield',earth='dirt-merged gravel',sand='sand',snow='snow',
    road='road railroad',paving='pavement-merged platform stairs',fence='fence-merged net',
    wall='wall-other-merged wall-stone wall-tile wall-wood wall-brick ceiling-merged door-stuff',
    window='window-other window-blind curtain mirror-stuff',floor='floor-other-merged floor-wood rug-merged',
    storage='cabinet-merged shelf',table='table-merged counter',cloth='blanket pillow towel')
def samples(split):
    d=np.load(split+'.npz')
    with zipfile.ZipFile('anno.zip') as z:
        rows=json.loads(z.read('annotations/captions_'+split+'2017.json'))['annotations']
    ids={k:i for i,k in enumerate(d['ids'])}
    texts,ix=[],[]
    for r in sorted(rows,key=lambda r:r['id']):
        if r['image_id'] in ids:
            ix.append(ids[r['image_id']])
            texts.append(r['caption'])
    a=np.zeros((len(d['names']),len(GROUPS)))
    for j,names in enumerate(GROUPS.values()):
        a[np.isin(d['names'],names.split()),j]=1
    y=d['counts']@a
    return texts,np.array(ix),y,d['ids']

def main():
    texts,ix,y,trainids=samples('train')
    # Unlabelled rows contribute no evidence. Learn visible fractions, normalize at inference.
    y=y.reshape(len(y),-1)/384
    vec=CountVectorizer(max_features=1800,binary=True,token_pattern=r'[a-z]+',dtype=np.float64)
    X=vec.fit_transform(texts)
    base=y[ix].mean(0)
    gram=(X.T@X).toarray()
    coeff=np.linalg.solve(gram+np.eye(X.shape[1])*35,X.T@(y[ix]-base))
    coeff=np.round(coeff*1000).astype(int)
    coeff[np.abs(coeff)<4]=0
    bank={w:[int(gram[j,j]),coeff[j].tolist()] for j,w in enumerate(vec.get_feature_names_out()) if coeff[j].any()}
    data=dict(groups=list(GROUPS),base=np.round(base*1000).astype(int).tolist(),words=bank)
    Path('world.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    print('train',len(trainids),len(texts),len(bank),flush=True)
    val,ii,V,valids=samples('val')
    assert not set(trainids)&set(valids)
    actual=V[ii]
    def normalize(m):
        return m/np.maximum(1e-9,m.sum(-1,keepdims=True))
    def score(pred):
        P=pred.reshape(actual.shape)
        votes=actual.sum(-1)
        acc=((P.argmax(-1)==actual.argmax(-1))*votes).sum(1)
        sq=(((normalize(P)-normalize(actual))**2).sum(-1)*votes).sum(1)
        def reduce(v):return np.bincount(ii,v)/np.maximum(1,np.bincount(ii,votes.sum(1)))
        return np.stack([reduce(acc),reduce(sq)],axis=1)
    baseline=np.broadcast_to(data['base'],(len(ii),len(base)))
    estimate=np.maximum(1,baseline+vec.transform(val)@coeff)
    blind=score(baseline)
    full=score(estimate)
    avg=score(np.broadcast_to(estimate.reshape(actual.shape).mean(1,keepdims=True),actual.shape))
    rng=np.random.default_rng(345)
    def ci(values):
        return np.percentile([rng.choice(values,len(values)).mean() for _ in range(4000)],[2.5,97.5]).tolist()
    result=dict(train_images=len(trainids),train_captions=len(texts),val_images=len(valids),val_captions=len(val),
                vocabulary=len(bank),metrics=['accuracy','squared error'],blind=blind.mean(0).tolist(),
                flat=avg.mean(0).tolist(),full=full.mean(0).tolist(),
                full_minus_blind_accuracy_ci=ci(full[:,0]-blind[:,0]),
                full_minus_flat_accuracy_ci=ci(full[:,0]-avg[:,0]))
    np.savez_compressed('per_image.npz',ids=valids,blind=blind,full=full,flat=avg)
    print(result)
    Path('validation.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
