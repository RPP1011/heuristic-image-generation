"""Measure copied local appearance with correspondences to the known foreground donor."""
from pathlib import Path
import json
from common import cv, write
from paint import alpha, image
import numpy as np


def main():
    plans = json.loads(Path('plans.json').read_text())
    records = json.loads(Path('training.json').read_text())
    results = []
    for row in json.loads(Path('run.json').read_text()):
        if 'reason' in row:
            continue
        key = row['key']
        frames = {k:cv.imread(f'out/{k}/{key}.png',0).astype('f') for k in ('context','reference','sketch','texture')}
        layers = plans[key]['foreground']
        for item in row['trace']['layers']:
            obj = layers[item['layer']]
            r = records[obj['source']]
            photo = image(r)
            m = alpha(photo.shape,[r['objects'][i] for i in obj['members']])
            u,v,a,b = cv.boundingRect(m)
            sl = np.s_[v:v+b,u:u+a]
            left,top,w,h = item['box']
            mask = cv.erode(cv.resize(m[sl], (w,h)),np.ones((11,11),'uint8')) > 240
            if mask.sum() < 250:
                continue
            origin = cv.cvtColor(photo,cv.COLOR_BGR2GRAY)[sl]
            donor = cv.resize(origin,(w,h), interpolation=cv.INTER_CUBIC).astype('f')
            def detail(field):
                x = (field-cv.GaussianBlur(field,(0,0),2.4))[mask]
                return (x-x.mean())/max(1e-4,float(x.std()))
            votes = {k:float(np.mean(detail(f[top:top+h,left:left+w])*detail(donor)))
                     for k,f in frames.items()}
            results.append(dict(key=key, layer=item['layer'], **votes))
    print('regions',len(results))
    stats = {k:np.percentile([r[k] for r in results],[5,50,95]).tolist() for k in ('context','reference','sketch','texture')}
    print(stats)
    write('reuse.json',dict(p05_median_p95=stats, regions=results))


if __name__ == '__main__':
    main()
