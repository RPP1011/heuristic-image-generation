"""Withhold species labels until after generating 512 portraits."""
import json
from pathlib import Path

import numpy as np
from common import REPO, encode
from sample import sample_pool
from appearance import importance, region, blend
from paint import warp, contact


def main():
    d = np.load('portraits.npz')
    train = d['split'] == 0
    rgb, masks = d['rgb'][train], d['mask'][train]
    rules = json.loads((REPO / 'shoe_grammar/grammar.json').read_text())
    shoe = np.load(REPO / 'surface/join.npz')
    rng = np.random.default_rng(152)
    _, _, _, _, shapes, donors = sample_pool(
        np.arange(len(masks)), masks, encode(masks), rules, shoe, rng, 512, 32)
    detail = importance(rgb, masks)
    pics = []
    for m, pair in zip(shapes, donors):
        a, b = (warp(rgb[i], masks[i], m, aligned=False) for i in pair)
        pics.append(blend(a, b, m, region(detail, m)))
    contact(np.stack(pics[:16]), 'pooled.png', 1)

    # Permute labels across the bank, preserving all reuse of a donor.
    labels = d['y'][train]
    def agree(y):
        return int(np.count_nonzero(y[donors[:, 0]] == y[donors[:, 1]]))
    counts = np.array([agree(rng.permutation(labels)) for _ in range(5000)])
    hist = np.bincount(labels[donors].sum(1), minlength=3).tolist()
    stats = dict(cat_cat=hist[0], mixed=hist[1], dog_dog=hist[2],
                 agreement=agree(labels) / len(pics), shuffled=float(counts.mean() / len(pics)),
                 null_95=np.percentile(counts / len(pics), [2.5, 97.5]).tolist(),
                 p_one_sided=(1 + int((counts >= agree(labels)).sum())) / (1 + len(counts)),
                 first_pairs=labels[donors[:16]].tolist(), sources=d['names'][train][donors[:16]].tolist())
    Path('pooled.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(stats)


if __name__ == '__main__':
    main()
