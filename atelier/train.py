"""Fit independent class samplers and keep improvements on the selection split."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
import argparse
import gzip
import json
from pathlib import Path
import urllib.request
import tempfile
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from sklearn.cluster import KMeans
from sklearn.utils.extmath import randomized_svd
from generate import draw, pixel_features, extract, grid, NAMES

def dataset(directory):
    """Private split of the small Fashion-MNIST t10k archive, stratified by class."""
    directory.mkdir(parents=True, exist_ok=True)
    def load(suffix, offset):
        file = directory / ('t10k-' + suffix + '-ubyte.gz')
        if not file.exists():
            base = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
            with urllib.request.urlopen(base + file.name, timeout=90) as f:
                file.write_bytes(f.read())
        with gzip.open(file) as f:
            return np.frombuffer(f.read()[offset:], dtype=np.uint8)
    images = load('images-idx3',16).reshape(10000,28,28).astype('f')/255
    labels = load('labels-idx1',8)
    rng = np.random.default_rng(314159)
    grouped = np.stack([rng.permutation(images[labels==c]) for c in range(10)])
    assert grouped.shape == (10,1000,28,28)
    return grouped[:,:750], grouped[:,750:875], grouped[:,875:]


def separate(image):
    # Extend object brightness into the surrounding space. This lets the model
    # move the silhouette without leaving dark halos at the old boundary.
    inside = image > max(.06, .17 * np.quantile(image,.95))
    if not inside.any():
        inside[14,14] = True
    outside, indices = distance_transform_edt(~inside, return_indices=True)
    distance = distance_transform_edt(inside) - outside
    shape = np.clip(distance/4, -1, 1)
    extended_gray = image[tuple(indices)]
    gray = gaussian_filter(extended_gray, .55)
    return np.array([shape, gray], dtype='f')


def fit_decoder(fields, images):
    # Ridge regression from 30 fixed local measurements to a gray value.
    x = pixel_features(fields).reshape(-1,30)[::5].astype(float)
    y = images.ravel()[::5].astype(float)
    return np.linalg.solve(x.T @ x + 2*np.eye(x.shape[1]), x.T @ y).astype('f')


def fit(images, fields, decoder, styles, rank, seed):
    # Style assignment uses a 14x14 thumbnail. Coordinates within a style
    # come from a truncated Gaussian with covariance fitted by SVD.
    thumb = images.reshape(-1,14,2,14,2).mean(axis=(2,4)).reshape(len(images),-1)
    if styles == 1:
        labels = np.zeros(len(images),dtype=int)
    else:
        labels = KMeans(n_clusters=styles, n_init=3,random_state=seed).fit_predict(thumb)
    matrix = (images if fields is None else fields).reshape(len(images),-1)
    groups = [matrix[labels==i] for i in range(styles)]
    groups = [x for x in groups if len(x)>=max(10,rank+2)]
    if not groups:
        groups = [matrix]
    means = np.stack([x.mean(axis=0) for x in groups])
    bases = []
    for j,x in enumerate(groups):
        _, singular, axes = randomized_svd(x-means[j], n_components=rank,
                                             n_iter=4, random_state=seed+j)
        bases.append(axes * (singular / np.sqrt(len(x)-1))[:,None])
    counts = np.array(list(map(len,groups)))
    result = dict(prob=counts/counts.sum(), mean=means.astype('e'),
                  basis=np.array(bases,dtype='e'))
    if fields is not None:
        result['decoder'] = decoder
    return result


def projections(images):
    """Fixed scalar measurements for comparing distributions, not paired pixels."""
    rows = images.reshape(len(images), -1)
    # Differencing distinguishes a blurred average garment from a crisp sample.
    dx = np.diff(images,axis=2).reshape(len(images),-1)
    dy = np.diff(images,axis=1).reshape(len(images),-1)
    edges = np.concatenate([dx,dy],axis=1)
    rng = np.random.default_rng(712)
    def project(x):
        matrix = rng.standard_normal((x.shape[1],128),dtype='f')
        return x @ matrix / np.sqrt(x.shape[1])
    return np.concatenate([rows[:,::5], project(rows), 2*project(edges)],axis=1)


def discrepancy(fake, real):
    # Average 1-D Wasserstein distance across fixed pixel, global and edge views.
    # Repeating real quantiles matches the larger empirical sample count.
    assert len(fake)%len(real)==0
    projected = np.sort(projections(fake),axis=0)
    projected = projected.reshape(len(real),-1,projected.shape[1])
    return float(np.abs(projected - np.sort(projections(real),axis=0)[:,None,:]).mean())


def score(model, real, seed):
    return discrepancy(draw(model, 4*len(real), seed), real)


def consider(best, candidate, validation, seed):
    if any(not np.isfinite(value).all() for value in candidate.values()):
        return best, False, None
    test_score = score(candidate, validation, seed)
    if np.isfinite(test_score) and test_score < best[0] - 1e-6:
        return (test_score, candidate), True, test_score
    return best, False, test_score


def checkpoint(path, weights, meta):
    # Finish writing a fresh archive before touching the destination.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez_compressed(tmp, **weights, metadata=json.dumps(meta))
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name,path)


def packed(models):
    return {f'c{c}_{k}':v for c,m in enumerate(models) for k,v in m.items()}

def train(directory, out, rounds):
    out.mkdir(parents=True,exist_ok=True)
    images, validation, _ = dataset(directory)
    active = out/'fashion.npz'
    if active.exists():
        with np.load(active) as archive:
            history = json.loads(str(archive['metadata']))
            models = [extract(archive,c) for c in range(10)]
    else:
        models = [fit(x,None,None,1,12,11) for x in images]
        history = [dict(round=0, description='single Gaussian on raw pixels, rank 12',
                        scores=[score(m,v,800+c) for c,(m,v) in enumerate(zip(models,validation))])]
        checkpoint(out/'round_000.npz',packed(models),history)
        checkpoint(active,packed(models),history)
    print('Start', np.mean(history[-1]['scores']),flush=True)
    fields = [np.stack([separate(im) for im in x]) for x in images]
    decoders = [fit_decoder(f,x) for f,x in zip(fields,images)]
    for iteration in range(len(history), len(history)+rounds):
        rng = np.random.default_rng(17+iteration)
        schedule = [(1,12),(4,10),(8,8),(12,10),(16,6),(12,16),(20,8),(24,6),(8,28),(14,24),(20,18),(25,12)]
        if iteration<=len(schedule):
            styles,rank=schedule[iteration-1]
        else:
            styles,rank=int(rng.integers(5,27)),int(rng.integers(6,29))
        accepted, scores, trials, winners = [], [], [], []
        for c,(x,f,d,real) in enumerate(zip(images,fields,decoders,validation)):
            candidate=fit(x,f,d,styles,rank,1000*iteration+c)
            incumbent=(history[-1]['scores'][c], models[c])
            (s,winner),changed,proposed=consider(incumbent,candidate,real,800+c)
            scores.append(s)
            trials.append(proposed)
            winners.append(winner)
            if changed:
                accepted.append(c)
        history.append(dict(round=iteration,styles=styles,rank=rank,
                            accepted=accepted, scores=scores, proposals=trials))
        print(iteration,styles,rank,accepted,np.mean(scores),flush=True)
        models=winners
        if accepted:
            checkpoint(out/f'round_{iteration:03}.npz',packed(models),history)
        checkpoint(active,packed(models),history)
    (out/'history.json').write_text(json.dumps(history,indent=2))
    grid(packed(models),range(10),10,123,1.,3).save(out/'preview.png')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--out',type=Path,default=Path('run'))
    cli.add_argument('--rounds',type=int,default=12)
    args=cli.parse_args()
    train(args.data,args.out,args.rounds)
