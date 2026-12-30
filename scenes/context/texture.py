"""Ablation. Remove fine foreground detail and predict a texture from other sources."""
from functools import lru_cache
import json
import time
from pathlib import Path

import numpy as np
from common import cv, write
from generate import Generator, resize, blur
from paint import render


def patches(array, stride):
    tile = np.lib.stride_tricks.sliding_window_view(array,(12,12))[::stride,::stride]
    return tile.reshape(-1,12,12).copy()


def structure(x):
    # Normalized luminance, low resolution patch geometry and local variance.
    low = x.reshape(-1,4,3,4,3).mean((2,4))
    mean = low.mean((1,2))
    std = low.std((1,2))
    unit = (low - mean[:,None,None]) / (std[:,None,None]+7)
    features = np.column_stack((unit.reshape(-1,16),mean/62,np.log1p(std)))
    return features.astype('f'), std


class Detail:
    def __init__(self, excluded):
        self.bank = Generator()
        self.excluded = excluded
        self.ids = {}
        self.window = np.outer(np.hanning(12),np.hanning(12)).astype('f')

    @lru_cache(maxsize=80)
    def dictionary(self, name):
        choices = [i for i in self.bank.groups[name] if self.bank.records[i]['image'] not in self.excluded][:16]
        self.ids[name] = choices
        low, high = [], []
        for i in choices:
            tex, _, m, ratio = self.bank.layer(i)
            for side in (84,156):
                y = cv.cvtColor(resize(tex,(side,side)),cv.COLOR_BGR2GRAY).astype('f')
                base = blur(y,1.65)
                ok = patches(resize(m,(side,side)),5).mean((1,2))>.84
                low.append(patches(base,5)[ok])
                high.append(patches(y-base,5)[ok])
        a,b = np.concatenate(low),np.concatenate(high)
        keep = np.random.default_rng(711).permutation(len(a))[:2400]
        desc, sig = structure(a[keep])
        return desc, sig, b[keep]

    def __call__(self,img,mask,items):
        h,w = mask.shape
        name = max(items,key=lambda a:a['area'])['name']
        desc,sigma,residual = self.dictionary(name)
        # The only access to the original foreground RGB is this low-pass sketch.
        long = 48
        size = max(8,round(long*w/max(h,w))),max(8,round(long*h/max(h,w)))
        sketch = cv.resize(img,size,interpolation=cv.INTER_AREA)
        coarse = sketch.copy()
        for step in (2,4,8):
            shape = size[0]*step,size[1]*step
            sketch = cv.resize(sketch,shape,interpolation=cv.INTER_CUBIC)
            y = cv.cvtColor(sketch,cv.COLOR_BGR2GRAY)
            smooth = blur(y,1.)
            pad = cv.copyMakeBorder(y,6,12,6,12,cv.BORDER_REFLECT)
            active = cv.copyMakeBorder(resize(mask,shape),6,12,6,12,cv.BORDER_CONSTANT)
            keep = np.where(patches(active,6).mean((1,2))>.15)[0]
            query, amp = structure(patches(pad,6)[keep])
            norm = np.sum(desc*desc,1)
            # Blend the two nearest residuals to limit repeated tiles.
            ids = []
            for start in range(0,len(query),256):
                score = 2*(query[start:start+256] @ desc.T) - norm
                ids.extend(np.argpartition(-score,1,axis=1)[:,:2])
            if not ids:
                continue
            ids = np.array(ids)
            gain = np.clip((amp[:,None]+3)/(sigma[ids]+3),.25,1.45)
            parts = (residual[ids]*gain[:,:,None,None]).mean(1) * self.window
            ncols = (pad.shape[1]-12)//6+1
            yy,xx = (keep//ncols)*6, (keep%ncols)*6
            field = np.zeros_like(pad)
            for a in range(12):
                for b in range(12):
                    field[yy+a,xx+b] += parts[:,a,b]
            detail = field[6:-12,6:-12] + .55*(y-smooth)
            sketch = np.clip(sketch + detail[:,:,None],0,255)
        return cv.resize(sketch,(w,h),interpolation=cv.INTER_CUBIC)


def main():
    plans = json.loads(Path('plans.json').read_text())
    records = json.loads(Path('training.json').read_text())
    used = {records[i]['image'] for p in plans.values() if 'error' not in p
            for i in p['backgrounds']+[o['source'] for o in p['foreground']]}
    model = Detail(used)
    for name in ('sketch','texture'):
        (Path('out')/name).mkdir(parents=True,exist_ok=True)
    def sketch(img,mask,items):
        h,w = mask.shape
        shape = (max(8,round(48*w/max(h,w))), max(8,round(48*h/max(h,w))))
        return cv.resize(cv.resize(img,shape,interpolation=cv.INTER_AREA),(w,h),interpolation=cv.INTER_CUBIC)
    times = []
    for key,p in plans.items():
        if 'error' in p:
            continue
        for name,synth in [('texture',model),('sketch',sketch)]:
            start = time.perf_counter()
            pic,_ = render(records,p,synth=synth)
            times.append(dict(key=key,method=name,render_s=time.perf_counter()-start))
            assert cv.imwrite(f'out/{name}/{key}.png',pic,[cv.IMWRITE_PNG_COMPRESSION,1])
        print(key,flush=True)
    write('texture_run.json', times)
    write('dictionary.json',{k:[model.bank.records[i]['image'] for i in ids] for k,ids in model.ids.items()})


if __name__ == '__main__':
    main()
