"""Learn relative polar configurations from discrete, frozen window labels."""
from pathlib import Path
from itertools import product
import numpy as np
import json

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'round5'
BRANCH = ('context', 'hierarchy', 'graph', 'repeat')
ANCHOR = 104
SECTORS = 16
STEP = .75
# Bin indices are shifted only for packing. Geometry is computed in log2 units.
SHAPE = (512, 24, 24, SECTORS)
SPLITS = ('train', 'name', 'cars', 'bikes')


def load(split):
    b = np.load(SOURCE/'work'/f'{split}_boxes.npy')
    ids, conf = [], []
    for feature in BRANCH:
        with np.load(SOURCE/feature/f'{split}.npz') as f:
            ids.append(f['ids'].astype(np.int32))
            conf.append(f['scores'])
    assert np.all(np.diff(b[:,0]) >= 0)
    return b, np.stack(ids), np.stack(conf)


def edges(b, ids):
    """List nonoverlapping anchor-partner pairs, with no preferred direction."""
    a = np.flatnonzero(ids[0]==ANCHOR)
    lo = np.searchsorted(b[:,0], b[a,0])
    hi = np.searchsorted(b[:,0], b[a,0]+1)
    j = np.concatenate([np.arange(l,h) for l,h in zip(lo,hi)])
    i = np.repeat(a,hi-lo)
    dx,dy = (b[j,1:3]-b[i,1:3]).T.astype(float)
    s,t = b[i,3].astype(float),b[j,3].astype(float)
    keep = np.maximum(abs(dx),abs(dy)) >= .5*(s+t)
    dx,dy,s,t = (u[keep] for u in (dx,dy,s,t))
    angle = np.arctan2(dy,dx)*SECTORS/(2*np.pi) % SECTORS
    radius = np.log2(np.hypot(dx,dy)/np.sqrt(s*t))/STEP
    ratio = np.log2(t/s)/STEP
    return dict(a=i[keep], j=j[keep], photo=b[i[keep],0], angle=angle,
                radius=radius, ratio=ratio)


def angle_diff(angle, center):
    return (angle-center+SECTORS/2)%SECTORS-SECTORS/2


def distance(e, m):
    return np.stack([angle_diff(e['angle'],m['angle']),
                     e['radius']-m['radius'],e['ratio']-m['ratio']],1)


def candidates(e, ids):
    """Count unique photos per word and bin. Use the mean over orientations as null."""
    n = int(e['photo'].max())+1
    coords = []
    # A coordinate votes at the two neighboring centers. The lower one wins ties.
    for a,r,s in product([0,1],repeat=3):
        u = (np.floor(e['angle']).astype('i')+a)%SECTORS
        v = np.floor(e['radius']).astype('i')+r+12
        w = np.floor(e['ratio']).astype('i')+s+12
        coords.append(np.ravel_multi_index((v,w,u),SHAPE[1:]))
    packed = np.stack(coords)
    result = []
    for h in range(len(BRANCH)):
        words = ids[h,e['j']].astype(np.int64)
        keys = (packed+words[None]*np.prod(SHAPE[1:]))*n+e['photo'][None]
        index = np.unique(keys)//n
        # Allocate only occupied radial/scale cells, with 16 orientations each.
        rows, inv = np.unique(index//SECTORS,return_inverse=True)
        hits = np.bincount(inv*SECTORS+index%SECTORS,minlength=len(rows)*SECTORS)
        hits = hits.reshape(-1,SECTORS)
        null = hits.mean(1,keepdims=True)
        merit = (hits-null)/np.sqrt(null+6.)
        for row,ang in zip(*np.where((hits>=20)&(merit>2))):
            label,r,s = np.unravel_index(rows[row],SHAPE[:3])
            result.append(dict(feature=BRANCH[h],word=int(label),radius=int(r)-12,
                               ratio=int(s)-12,angle=int(ang),photos=int(hits[row,ang]),
                               expected=float(null[row,0]),merit=float(merit[row,ang])))
    return sorted(result,key=lambda x:-x['merit'])


def matches(d):
    # Bin h contains coordinates [h-1, h+1). This exactly matches floor and floor+1.
    return ((d>=-1)&(d<1)).all(1)


def choose(e,ids,cands):
    selected, supports = [],[]
    for m in cands:
        if sum(abs(angle_diff(m['angle'],t['angle']))<=1 for t in selected) >= 2:
            continue
        h = BRANCH.index(m['feature'])
        mask = (ids[h,e['j']]==m['word']) & matches(distance(e,m))
        support = set(e['photo'][mask])
        assert len(support)==m['photos']
        duplicate = False
        for t,prev in zip(selected,supports):
            # Suppress repeated views of the same arrangement across dictionaries.
            overlap = len(support & prev)/min(len(support),len(prev))
            near = (abs(angle_diff(m['angle'],t['angle']))<=1 and
                    abs(m['radius']-t['radius'])<=1 and abs(m['ratio']-t['ratio'])<=1)
            alias = np.mean(ids[BRANCH.index(t['feature']),e['j'][mask]]==t['word'])
            if near or overlap>.65 or alias>.5:
                duplicate = True
                break
        if not duplicate:
            selected.append(m)
            supports.append(support)
            if len(selected)==6:
                break
    return selected


def fit():
    b,ids,conf = load('train')
    e = edges(b,ids)
    c = candidates(e,ids)
    print(len(c),'candidates')
    modes = choose(e,ids,c)
    for m in modes:
        print(m)
    assert len(modes)==6
    return modes


def pair_rows(b,ids,conf,e,m):
    """Rank matching pairs and keep one per source photo."""
    h = BRANCH.index(m['feature'])
    d = distance(e,m)
    ii = np.flatnonzero(matches(d)&(ids[h,e['j']]==m['word']))
    a,j = e['a'][ii],e['j'][ii]
    quality = .5*(conf[0,a]+conf[h,j]) - .1*(d[ii]**2).mean(1)
    order = np.argsort(-quality,kind='stable')
    _, first = np.unique(e['photo'][ii[order]],return_index=True)
    k = order[np.sort(first)]
    return np.stack([a[k],j[k]],axis=1),quality[k]


def third_positions(b,rows):
    """Position in a coordinate system defined by each selected pair."""
    if not len(rows):
        return np.zeros((0,5),int)
    a,j = rows.T
    lo = np.searchsorted(b[:,0],b[a,0])
    hi = np.searchsorted(b[:,0],b[a,0]+1)
    q = np.repeat(np.arange(len(a)),hi-lo)
    w = np.concatenate([np.arange(l,h) for l,h in zip(lo,hi)])
    first,last,extra = b[a[q],1:].astype(float),b[j[q],1:].astype(float),b[w,1:].astype(float)
    keep = np.ones(len(q),bool)
    for y in (first,last):
        keep &= np.abs(y[:,:2]-extra[:,:2]).max(1) >= (y[:,2]+extra[:,2])/2
    dx,dy = (last[:,:2]-first[:,:2]).T
    xx,yy = (extra[:,:2]-.5*(first[:,:2]+last[:,:2])).T
    norm = dx**2+dy**2
    u = (dx*xx+dy*yy)/norm
    v = (dx*yy-dy*xx)/norm
    scale = np.log2(extra[:,2]/np.sqrt(first[:,2]*last[:,2]))
    loc = np.rint(np.stack([2*u,2*v,scale],axis=1)).astype(int)
    return np.column_stack([q,w,loc])[keep]


def learn_third(b,ids,rows):
    # Count each relative cell / word combination at most once per photo.
    pos = third_positions(b,rows)
    q,w = pos[:,:2].T
    best = None
    for h,name in enumerate(BRANCH):
        x = np.column_stack([ids[h,w],pos[:,2:],q])
        x = np.unique(x,axis=0)
        modes,k = np.unique(x[:,:4],axis=0,return_counts=True)
        if not len(k):
            continue
        t = k.argmax()
        if best is None or k[t]>best['support']:
            best = dict(feature=name,word=int(modes[t,0]),cell=modes[t,1:].tolist(),support=int(k[t]))
    return best


def freeze():
    modes = fit()
    b,ids,conf = load('train')
    e = edges(b,ids)
    for m in modes:
        rows, _ = pair_rows(b,ids,conf,e,m)
        m['third'] = learn_third(b,ids,rows)
    (HERE/'modes.json').write_text(json.dumps(modes,indent=2)+'\n')


def exact_tail(p,n):
    """Tail of the count of hits in independent photos under a specified shuffle."""
    total = np.array([1.])
    for prob in p[p>0]:
        total = np.convolve(total,[1-prob,prob])
    return dict(expected=float(p.sum()),upper_tail=float(total[n:].sum()))


def shuffled(b,label,slots,exclude=()):
    """Exact probability per photo under exchange within photo and scale octave."""
    from scipy.special import gammaln
    key = 32*b[:,0]+np.floor(np.log2(b[:,3])).astype(int)
    size = int(key.max())+1
    keep = np.ones(len(b),bool)
    keep[np.asarray(exclude,dtype=int)] = False
    n = np.bincount(key[keep],minlength=size)
    k = np.bincount(key[label&keep],minlength=size)
    s = np.bincount(key[np.unique(slots)],minlength=size)
    assert np.all(s<=n)
    # P(no hit) = C(n-k, s) / C(n, s).
    logmiss = (gammaln(n-k+1)-gammaln(n-k-s+1)+gammaln(n-s+1)-gammaln(n+1))
    photo = np.bincount(np.arange(size)//32,weights=logmiss)
    return np.clip(-np.expm1(photo),0.,1.)


def score_mode(b,ids,conf,e,m):
    rows,score = pair_rows(b,ids,conf,e,m)
    label = ids[BRANCH.index(m['feature'])]==m['word']
    d = distance(e,m)
    eligible = e['j'][matches(d)]
    perm = exact_tail(shuffled(b,label,eligible),len(rows))
    radial = matches(d[:,1:])&label[e['j']]
    photo = e['photo'][radial]
    angle = e['angle'][radial]
    # One random angular offset per photograph, shared by every pair in it.
    prob = np.zeros(1+int(b[:,0].max()))
    for t in range(SECTORS):
        good = matches(angle_diff(angle,t)[:,None])
        prob[np.unique(photo[good])] += 1/SECTORS
    spin = exact_tail(prob,len(rows))
    c = m['third']
    pos = third_positions(b,rows)
    q,w = pos[(pos[:,2:]==c['cell']).all(1),:2].T
    hit = ids[BRANCH.index(c['feature'])]==c['word']
    count = len(np.unique(q[hit[w]]))
    third = exact_tail(shuffled(b,hit,w,exclude=rows.ravel()),count)
    stats = dict(photos=len(rows),rotated=spin,shuffled=perm,
                 third_photos=count,third_shuffled=third)
    return rows,score,stats


def evaluate():
    modes = json.loads((HERE/'modes.json').read_text())
    reports, pairs, scores = {},{},{}
    for split in SPLITS:
        b,ids,conf = load(split)
        e = edges(b,ids)
        out = np.full((6,40,2),-1,'i')
        rank = np.full((6,40),-np.inf,'d')
        metrics = []
        for t,m in enumerate(modes):
            rows,values,stats = score_mode(b,ids,conf,e,m)
            out[t,:len(rows)] = rows[:40]
            rank[t,:len(rows)] = values[:40]
            if split=='train':
                assert m['photos']==len(rows) and m['third']['support']==stats['third_photos']
                assert abs(m['expected']-stats['rotated']['expected'])<1.e-9
            metrics.append(stats)
        pairs[split],scores[split] = out,rank
        reports[split] = dict(anchor_photos=len(np.unique(b[ids[0]==ANCHOR,0])),modes=metrics)
        print(split,[x['photos'] for x in metrics])
    np.savez(HERE/'pairs.npz',**pairs)
    np.savez(HERE/'pair_scores.npz',**scores)
    (HERE/'diagnostic.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__ == '__main__':
    import sys
    if 'fit' in sys.argv[1:]:
        freeze()
    if 'evaluate' in sys.argv[1:]:
        evaluate()
