"""Gather normalized shape descriptors and surrounding colors from training photos."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np

from bank import BANK
cv.setNumThreads(1)


def read(r):
    image = cv.imread(str(BANK / r['image']))
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for v in r['polys']:
        pts = np.asarray(v).reshape(-1, 2)
        cv.fillPoly(mask, [np.rint(pts * 16).astype('i')], 255, shift=4)
    x, y, a, b = cv.boundingRect(mask)
    box = np.s_[y:y+b, x:x+a]
    return image, mask, box


def features(r):
    image, mask, box = read(r)
    crop = mask[box]
    h, w = crop.shape
    thumb = cv.resize(crop, (24, 24), interpolation=cv.INTER_AREA).astype('f') / 255
    touches = sum((mask[0].any(), mask[-1].any(), mask[:, 0].any(), mask[:, -1].any()))
    # Long straight cuts and very coarse polygons often indicate truncated objects.
    cuts = max(thumb[0].mean(), thumb[-1].mean(), thumb[:, 0].mean(), thumb[:, -1].mean())
    cost = .19*touches + .11*cuts + .13*(max(map(len, r['polys'])) < 24)
    field = cv.resize(image, (16, 16), interpolation=cv.INTER_AREA)
    outside = cv.resize(mask, (16, 16), interpolation=cv.INTER_AREA) < 24
    med = np.median(field.reshape(-1, 3), axis=0)
    bands = []
    for sl in (slice(0, 7), slice(7, 12), slice(12, 16)):
        v = field[sl][outside[sl]]
        bands.append(np.median(v, axis=0) if len(v) else med)
    return thumb, np.log(w / h), bands, cost


def main():
    records = json.loads((BANK / 'selection.json').read_text())
    pools = defaultdict(list)
    with ThreadPoolExecutor(6) as pool:
        values = list(pool.map(features, records))
    for i, r in enumerate(records):
        pools[r['name']].append(i)
    for ids in pools.values():
        masks, aspects, bands, costs = map(np.stack, zip(*(values[i] for i in ids)))
        for j, i in enumerate(ids):
            dist = np.mean((masks - masks[j])**2, (1, 2)) + .15*(aspects-aspects[j])**2
            records[i]['neighbors'] = [ids[k] for k in np.argsort(dist) if k != j][:6]
            records[i]['distance'] = float(np.sort(dist)[1:5].mean())
            records[i]['cost'] = float(costs[j])
            records[i]['bands'] = bands[j].tolist()
    (BANK / 'model.json').write_text(json.dumps(records))
    print(len(pools), 'categories,', len(records), 'examples')


if __name__ == '__main__':
    main()
