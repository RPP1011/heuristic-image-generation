"""Reuse frozen shoe rules and contour weights with a new bank of portraits."""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from common import REPO, encode
from contour import predict, iou
from generate import draw
from paint import summary, neighbors, pairs

N = 256  # per species


def sample_pool(ids, masks, rows, rules, shoe, rng, count, clusters):
    groups = MiniBatchKMeans(n_clusters=clusters, n_init=3, random_state=4,
                             batch_size=512).fit_predict(summary(masks[ids]))
    valid = np.flatnonzero(np.bincount(groups)[groups] >= 27)
    draws = []
    for k in rng.choice(valid, count):
        pool = ids[groups == groups[k]]
        draws.append(draw(pool, rows, masks, rules, rng))
    prog, hard, control, aim = zip(*draws)
    shape = predict(np.stack(hard), shoe['tree']) >= shoe['t']
    assert shape.any((1, 2)).all()
    pair = ids[pairs(neighbors(masks[ids], shape), rng)]
    return prog, hard, control, aim, shape, pair


def main():
    data = np.load('portraits.npz')
    train = data['split'] == 0
    labels, masks = data['y'][train], data['mask'][train]
    rows = encode(masks)
    assert len(rows) == len(masks)
    rules = json.loads((REPO / 'shoe_grammar/grammar.json').read_text())
    shoe = np.load(REPO / 'surface/join.npz')
    rng = np.random.default_rng(152)
    targets, donors, programs = [], [], []
    raw, random, aims = [], [], []
    for y in (0, 1):
        ids = np.flatnonzero(labels == y)
        prog, hard, control, aim, shape, pair = sample_pool(
            ids, masks, rows, rules, shoe, rng, N, 16)
        assert (labels[pair] == y).all() and (pair[:, 0] != pair[:, 1]).all()
        programs.extend(prog)
        targets.extend(shape)
        donors.extend(pair)
        raw.extend(hard)
        random.extend(control)
        aims.extend(aim)
        print('sampled', y, len(prog))
    targets, donors, aims = map(np.stack, (targets, donors, aims))
    originals = {np.packbits(a).tobytes() for a in masks}
    keys = [np.packbits(a).tobytes() for a in targets]
    stats = dict(total=len(targets), unique_masks=len(set(keys)),
                 training_matches=sum(k in originals for k in keys),
                 uses_shoe_macros=sum(any(n[0] >= 8 for n in p) for p in programs),
                 mean_roots=float(np.mean(list(map(len, programs)))),
                 target_iou=float(iou(np.stack(raw), aims).mean()),
                 random_iou=float(iou(np.stack(random), aims).mean()))
    print(stats)
    np.savez_compressed('draws.npz', mask=targets, pair=donors, y=np.repeat([0, 1], N))
    Path('sampling.json').write_text(json.dumps(stats, indent=2) + '\n')
    ids = np.r_[0:12, N:N+12]
    examples = [dict(index=int(i), nodes=programs[i], sources=data['names'][train][donors[i]].tolist())
                for i in ids]
    Path('examples.json').write_text(json.dumps(examples) + '\n')


if __name__ == '__main__':
    main()
