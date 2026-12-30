"""Construct a caption index with normalized boxes and associated foreground masks."""
import json
from collections import defaultdict, Counter
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from common import ROOT
from bank import BASE


def main():
    if not Path('anno.zip').exists():
        urlretrieve(BASE+'annotations/annotations_trainval2017.zip', 'download.zip')
        Path('download.zip').replace('anno.zip')
    with zipfile.ZipFile('anno.zip') as z:
        d = json.load(z.open('annotations/instances_train2017.json'))
        labels = {r['id']:r['name'] for r in d['categories']}
        images = {r['id']:dict(image=r['file_name'], width=r['width'], height=r['height'],
                               license=r['license'], source=r['flickr_url'], objects=[], captions=[])
                  for r in d['images'] if r['license'] in (4,5)}
        for a in d['annotations']:
            r = images.get(a['image_id'])
            if not r or a['iscrowd'] or not a['segmentation']:
                continue
            x,y,w,h = a['bbox']
            W,H = r['width'],r['height']
            size = a['area']/(W*H)
            if min(w,h) < 5 or size < .0007:
                continue
            edge = sum(s<2 for s in (x,y,W-x-w,H-y-h))
            r['objects'].append(dict(name=labels[a['category_id']], area=size, id=a['id'],
                                 box=[(x+w/2)/W, (y+h/2)/H, w/W, h/H], cut=edge,
                                 polys=a['segmentation']))
        del d
        for a in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if a['image_id'] in images:
                images[a['image_id']]['captions'].append(a['caption'])
    records = [v for _,v in sorted(images.items()) if v['captions']]
    for r in records:
        r['objects'].sort(key=lambda k:-k['area'])
    print('indexed',len(records),'images')
    Path('training.json').write_text(json.dumps(records, separators=(',',':')))


if __name__ == '__main__':
    main()
