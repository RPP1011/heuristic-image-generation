"""Compare appearance operations with the same programs and donor pairs."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, sobel
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from common import interval
from paint import assemble, composite, warp, combine, contact
from judge import describe


def importance(images, masks):
    """Estimate where aligned photos consistently carry interior detail."""
    total = np.zeros((64, 64))
    for img, mask in zip(images, masks):
        grey = img.mean(2)
        grad = np.hypot(sobel(grey, axis=0), sobel(grey, axis=1))
        grad *= binary_erosion(mask, iterations=2)
        total += grad / max(grad.sum(), 1)
    return gaussian_filter(total / len(images), 3)


def region(score, target):
    # Reserve the most informative 60% of the program for one source.
    threshold = np.quantile(score[target], .40)
    return gaussian_filter((score >= threshold).astype('f'), 2.2)


def blend(a, b, m, w):
    delta = (b[m].mean(0) - a[m].mean(0)) * .44
    w = w[:, :, None]
    return composite(w * (a + delta) + (1 - w) * (b - delta), m)


def main():
    data, draws = np.load('portraits.npz'), np.load('draws.npz')
    tr = data['split'] == 0
    rgb, masks, labels = (data[k][tr] for k in ('rgb', 'mask', 'y'))
    assert set(data['names'][tr]).isdisjoint(data['names'][~tr])
    scores = [importance(rgb[labels == y], masks[labels == y]) for y in (0, 1)]
    y, x = np.ogrid[:64, :64]
    center = -((x - 31.5)**2 + (y - 31.5)**2)
    generated = {k: [] for k in ('shoe', 'seam', 'center', 'detail', 'single', 'flat')}
    weights = []
    truth = draws['y']
    for label, m, pair in zip(truth, draws['mask'], draws['pair']):
        a, b = (warp(rgb[i], masks[i], m, aligned=False) for i in pair)
        w = region(scores[label], m)
        generated['shoe'].append(assemble(rgb, masks, pair, m)[0])
        generated['seam'].append(composite(combine(a, b, m)[0], m))
        generated['center'].append(blend(a, b, m, region(center, m)))
        generated['detail'].append(blend(a, b, m, w))
        generated['single'].append(composite(a, m))
        generated['flat'].append(composite(np.full_like(a, .45), m))
        weights.append(w)
    imgs = {k: np.stack(v) for k, v in generated.items()}
    ref = np.stack([composite(a / 255., b) for a, b in zip(data['rgb'][~tr], data['mask'][~tr])])
    features, y = describe(ref), data['y'][~tr]
    model = RidgeClassifier(alpha=1, class_weight='balanced')
    cv = StratifiedKFold(5, shuffle=True, random_state=37)
    pred = cross_val_predict(model, features, y, cv=cv)
    model.fit(features, y)
    stats = dict(training=np.bincount(labels).tolist(), probe=np.bincount(y).tolist(),
                 reference_cv=float(balanced_accuracy_score(y, pred)))
    correct = {}
    for name, arr in imgs.items():
        p = model.predict(describe(arr))
        correct[name] = (truth == p).astype(float)
        stats[name] = dict(balanced=float(balanced_accuracy_score(truth, p)),
                           cat=float(correct[name][truth == 0].mean()),
                           dog=float(correct[name][truth == 1].mean()))
    for name in ('shoe', 'seam', 'center', 'single'):
        diff = correct['detail'] - correct[name]
        stats['detail_minus_' + name] = dict(mean=float(diff.mean()), ci95=interval(diff))
    stats['donor_A_p05_median_p95'] = np.percentile(
        [w[m].mean() for w, m in zip(weights, draws['mask'])], [5, 50, 95]).tolist()
    print(stats)
    Path('appearance.json').write_text(json.dumps(stats, indent=2) + '\n')
    ids = np.r_[0:12, len(truth)//2:len(truth)//2+12]
    np.savez_compressed('panel.npz', **{k: v[ids] for k, v in imgs.items() if k != 'flat'},
                        weight=np.rint(np.stack(weights)[ids] * 255).astype('uint8'),
                        mask=draws['mask'][ids], score=scores)
    ids = np.r_[0:8, len(truth)//2:len(truth)//2+8]
    contact(np.concatenate([imgs[k][ids] for k in ('shoe', 'detail')]), 'preview.png')


if __name__ == '__main__':
    main()
