"""Transfer of a frozen shoe operation to held-out animal silhouettes."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from common import REPO, encode, interval
from contour import fit, predict, render, iou


def main():
    d = np.load('whole.npz')
    masks = np.unpackbits(d['bits'], axis=2).astype(bool)
    train, val, test = (d['split'] == i for i in range(3))
    rows = encode(masks)
    raw = np.stack([render(row) for row in rows.tolist()])
    print('encoded', len(raw), 'empty', int((~raw.any((1, 2))).sum()))
    shoe = np.load(REPO / 'surface/join.npz')
    pet = fit(raw[train], masks[train])
    v = predict(raw[val], pet)
    grid = np.arange(300, 711, 25) / 1000
    t = max(grid, key=lambda x: iou(v >= x, masks[val]).mean())
    np.savez_compressed('pet_tree.npz', tree=pet, t=t)
    a, y = raw[test], masks[test]
    blur = gaussian_filter(a.astype('f'), (0, float(shoe['sigma']), float(shoe['sigma'])))
    new = predict(a, pet)
    scores = dict(union=iou(a, y), blur=iou(blur >= shoe['gt'], y),
                  shoe=iou(predict(a, shoe['tree']) >= shoe['t'], y),
                  pet_fixed=iou(new >= shoe['t'], y), pet=iou(new >= t, y))
    result = dict(split=np.bincount(d['split']).tolist(), pet_threshold=float(t),
                  shoe_threshold=float(shoe['t']), sigma=float(shoe['sigma']),
                  blur_threshold=float(shoe['gt']))
    for name, subset in [('all', test[test]), ('cat', d['y'][test] == 0), ('dog', d['y'][test] == 1)]:
        result[name] = dict(n=int(subset.sum()), **{k: float(z[subset].mean()) for k, z in scores.items()})
    for p, q in [('pet', 'shoe'), ('shoe', 'blur'), ('shoe', 'union')]:
        diff = scores[p] - scores[q]
        result[p + '_minus_' + q] = dict(mean=float(diff.mean()), ci95=interval(diff))
    print(result)
    Path('transfer.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
