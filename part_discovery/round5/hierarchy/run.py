"""An unsupervised hierarchy of visual words, local arrangements, and parts."""
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
BATCH = 128
K = 384
LEVELS = (160, 256, K)
SEED = 58012


def normalize(x):
    return x / np.sqrt(np.einsum('...i,...i->...',x,x)[...,None] + 1.e-10)


def gradient_state():
    # Restrict the ImageNet encoder to its signed gradient projection.
    with np.load(HERE.parents[1]/'encoder.npz') as f:
        w = f['w'].astype('f')
        b = f['b'].astype('f')
    # Undo whitening gains, which otherwise emphasize high-frequency detail.
    gain = np.linalg.norm(w, axis=0)
    # Retain the contrast sign at lower weight than edge orientation.
    mix = w.reshape(16,8,-1)
    w = (.75*mix + .25*np.roll(mix,4,axis=1)).reshape(w.shape)
    return dict(proj=w/gain, bias=b/gain)


def resample(n,m):
    # Separable triangular resampling, centered on the histogram cells.
    delta = (np.arange(m)[:,None] + .5) * n/m - (np.arange(n) + .5)
    weights = np.maximum(n/m-np.abs(delta),0)
    return (weights/weights.sum(axis=1, keepdims=True)).astype('f')


POOL = resample(40,12)
LOCAL = np.array([[(y+i)*12+x+j for i in range(4) for j in range(4)]
                  for y in range(0,9,2) for x in range(0,9,2)])
GROUP = np.array([[(y+i)*5+x+j for i in range(3) for j in range(3)]
                  for y in range(3) for x in range(3)])


def local(state, imgs):
    """Each 40×40 window maps to 25 overlapping local gradient codes."""
    x = imgs.astype('f')
    dx, dy = np.zeros_like(x), np.zeros_like(x)
    dx[:,:,1:-1] = x[:,:,2:] - x[:,:,:-2]
    dy[:,1:-1] = x[:,2:] - x[:,:-2]
    angle = np.arctan2(dy,dx).ravel()*(4/np.pi) + 8
    mag = np.sqrt(dx*dx+dy*dy).ravel()
    j = angle.astype('i')
    a = (angle-j.astype('f'))*mag
    h = np.zeros(8*j.size,'f')
    offset = np.arange(len(j),dtype='i')*8
    h[offset+(j&7)] = mag-a
    h[offset+((j+1)&7)] = a
    v = (POOL @ h.reshape(len(x),40,-1)).reshape(len(x),12,40,8)
    v = (POOL @ v).reshape(len(x),144,8)
    q = v[:,LOCAL].reshape(-1,128)
    np.sqrt(q / (q.sum(axis=1, keepdims=True)+32), out=q)
    return q @ state['proj'] + state['bias']


def best(x, centers):
    dots = x @ centers.T
    ids = dots.argmax(1)
    return ids, dots[np.arange(len(x)),ids]


def batches(n,size=BATCH):
    for start in range(0,n,size):
        yield slice(start,min(n,start+size))


def cluster(x, k, rng, steps=18):
    """Stochastic spherical Lloyd iterations followed by full-data polishing."""
    c = x[rng.choice(len(x),k,replace=False)].copy()
    for t in range(steps):
        if t < steps-3:
            sample = x[rng.integers(len(x),size=min(len(x),k*96))]
        else:
            sample = x
        ids = np.empty(len(sample),dtype=np.int32)
        for sl in batches(len(sample),4096):
            ids[sl], _ = best(sample[sl],c)
        count = np.bincount(ids,minlength=k)
        order = np.argsort(ids,kind='stable')
        sums = np.add.reduceat(sample[order],np.cumsum(count[count>0])-count[count>0],axis=0)
        c[count>0] = normalize(sums)
        if (count == 0).any():
            c[count==0] = sample[rng.integers(len(sample),size=(count==0).sum())]
    return c


def embedding(centers, dim):
    """A compact codebook with one vector per word, fit to these prototypes."""
    mean = centers.mean(axis=0)
    c = (centers-mean).astype('d')
    _, vecs = np.linalg.eigh(c.T @ c)
    return normalize((c @ vecs[:,-dim:]).astype('f'))


def arrangements(state, local_ids):
    return state['code1'][local_ids[:,GROUP]].reshape(len(local_ids)*9,-1)/3


def parts(state, local_ids):
    """Represent each arrangement with its two strongest subpart codes."""
    r = arrangements(state,local_ids)
    sim = r @ state['subparts'].T
    rows = np.arange(len(r))
    i = sim.argmax(1)
    first = sim[rows,i]
    sim[rows,i] = -np.inf
    j = sim.argmax(1)
    weight = np.exp(14*(sim[rows,j]-first))
    a = state['code2'][i] + weight[:,None]*state['code2'][j]
    return normalize(a).reshape(len(local_ids),-1)/3


def words(state, imgs):
    x = normalize(local(state,imgs)-state['mean'])
    return best(x,state['words'])[0].reshape(len(imgs),25)


def all_words(state, imgs):
    result = np.empty((len(imgs),25),'u1')
    for sl in batches(len(imgs)):
        result[sl] = words(state,imgs[sl])
    return result


def fit(imgs):
    """Use only the unlabeled train windows. Return their word IDs for reuse."""
    rng = np.random.default_rng(SEED)
    state = gradient_state()
    # Draw windows uniformly without replacement. Include all positions.
    select = rng.choice(len(imgs),min(len(imgs),6144),replace=False)
    h = np.concatenate([local(state,imgs[select[sl]]) for sl in batches(len(select))])
    state['mean'] = h.mean(0, dtype='d').astype('f')
    state['words'] = cluster(normalize(h-state['mean']), LEVELS[0], rng)
    state['code1'] = embedding(state['words'], 16)
    del h
    print('Fitted local words',flush=True)
    train_ids = all_words(state,imgs)
    print('Encoded train', train_ids.shape,flush=True)

    chosen = rng.choice(len(imgs),min(len(imgs),12288),replace=False)
    a = arrangements(state,train_ids[chosen])
    state['subparts'] = cluster(a, LEVELS[1], rng)
    state['code2'] = embedding(state['subparts'], 24)
    del a
    print('Fitted subparts',flush=True)

    subset = rng.choice(len(imgs),min(len(imgs),81920),replace=False)
    x = np.empty((len(subset),216),'f')
    for sl in batches(len(subset)):
        x[sl] = parts(state,train_ids[subset[sl]])
    state['parts'] = cluster(x, K, rng, steps=32)
    return state, train_ids


def save(state):
    np.savez_compressed(HERE/'weights.npz',**state)


def load():
    with np.load(HERE/'weights.npz') as archive:
        return dict(archive)


def vote(state, local_ids):
    """Return nearest arrangement cluster and a score including fit margin."""
    v = parts(state,local_ids) @ state['parts'].T
    ids = v.argmax(1)
    rows = np.arange(len(ids))
    first = v[rows,ids]
    v[rows,ids] = -np.inf
    score = first + .5*(first-v.max(1))
    return ids, score


def assign_words(state, local_ids):
    ids = np.empty(len(local_ids),dtype=np.int32)
    scores = np.empty(len(local_ids),dtype=np.float32)
    for sl in batches(len(ids)):
        ids[sl],scores[sl] = vote(state,local_ids[sl])
    return ids,scores


def assign(state, imgs):
    return assign_words(state,all_words(state,imgs))


def cache(state, split, local_ids):
    ids,scores = assign_words(state,local_ids)
    assert np.isfinite(scores).all()
    path = HERE/(split+'.npz')
    tmp = HERE/(split+'.tmp.npz')
    np.savez_compressed(tmp, ids=ids, scores=scores)
    tmp.replace(path)
    print('Cached',split,len(ids),flush=True)


def main(splits):
    from round5.shared import data
    start = time.monotonic()
    for split in splits:
        imgs, _ = data(split)
        if split=='train':
            state, local_ids = fit(imgs)
            save(state)
        else:
            state = load()
            local_ids = all_words(state,imgs)
        cache(state,split,local_ids)
        print('Elapsed',round(time.monotonic()-start,2),flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['train','name','cars','bikes'])
