"""Choose usable non-crowd exemplars. No evaluation prompts are read here."""
import json
import threading
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

import requests
import numpy as np

BASE = "https://s3.amazonaws.com/images.cocodataset.org/"
BANK = Path('bank')


def select():
    zipname = Path('anno.zip')
    if not zipname.exists():
        urlretrieve(BASE + 'annotations/annotations_trainval2017.zip', 'download.zip')
        Path('download.zip').replace(zipname)
    with zipfile.ZipFile(zipname) as f:
        data = json.load(f.open('annotations/instances_train2017.json'))
    names = {c['id']: c['name'] for c in data['categories']}
    images = {i['id']: i for i in data['images'] if i['license'] in (4, 5)}
    print('eligible images', len(images), flush=True)
    pools = defaultdict(list)
    for a in data['annotations']:
        i = images.get(a['image_id'])
        if not i or a['iscrowd'] or not a['segmentation']:
            continue
        x, y, w, h = a['bbox']
        area = a['area']
        if min(w, h) < 10 or area < 120:
            continue
        edge = sum(z < 2 for z in (x, y, i['width']-x-w, i['height']-y-h))
        pieces = len(a['segmentation'])
        fill = area / (w*h)
        quality = (area ** .54) * (.55 + fill) * (.22 ** edge) / pieces ** .55
        pools[names[a['category_id']]].append((quality, a['id'], a))
    used = set()
    records = []
    for name in sorted(names.values(), key=lambda n: len(pools[n])):
        count = 0
        for score, _, a in sorted(pools[name], reverse=True):
            i = images[a['image_id']]
            if i['id'] in used:
                continue
            used.add(i['id'])
            records.append(dict(name=name, rank=count, image=i['file_name'], license=i['license'],
                                source=i['flickr_url'], box=a['bbox'], polys=a['segmentation'],
                                annotation=a['id']))
            count += 1
            if count == 40:
                break
        if count < 40:
            print(name, count)
    assert len(set(x['name'] for x in records)) == 80
    print('records', len(records), flush=True)
    return records


local = threading.local()


def download(record):
    dst = BANK / record['image']
    if dst.exists():
        return
    if not hasattr(local, 'session'):
        local.session = requests.Session()
    for retry in range(4):
        try:
            r = local.session.get(BASE + 'train2017/' + dst.name, timeout=18)
            r.raise_for_status()
            if not r.content.startswith(b'\xff\xd8'):
                raise ValueError('invalid JPEG')
            tmp = dst.with_suffix('.part')
            tmp.write_bytes(r.content)
            tmp.replace(dst)
            return
        except (requests.RequestException, ValueError):
            if retry == 3:
                raise


if __name__ == '__main__':
    BANK.mkdir(exist_ok=True)
    path = BANK / 'selection.json'
    if not path.exists():
        path.write_text(json.dumps(select()))
    with ThreadPoolExecutor(14) as pool:
        for n, _ in enumerate(pool.map(download, json.loads(path.read_text())), 1):
            if n % 500 == 0:
                print(n, flush=True)
    print('bank complete')
