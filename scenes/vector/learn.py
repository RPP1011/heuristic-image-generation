"""Find compatible, disjoint groups of fragments. Keep no full image in the generator."""
import sys
from pathlib import Path
import base64
import json
from itertools import combinations

import cv2 as cv
import numpy as np

if not Path(__file__).with_name('generate.py').exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import Generator, resize, blur

D = 192
GRID = 40
SPLITS = (15,17,19,21,23,25)
cv.setNumThreads(1)


def contours(mask, epsilon, area):
    # Base64-encoded streams of [vertex count, unsigned x,y pairs].
    values = bytearray()
    for c in cv.findContours(mask.astype('uint8'), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(c) < area:
            continue
        p = cv.approxPolyDP(c,epsilon,True).reshape(-1,2)
        if len(p) < 3:
            continue
        values.extend(len(p).to_bytes(2,'little'))
        values.extend(p.astype('uint8').tobytes())
    return base64.b64encode(values).decode()


def warp_fragment(entry, flip, axis, split, right, boundary):
    image, mask = entry['image'],entry['mask']
    if flip:
        image,mask = image[:,::-1],mask[:,::-1]
    if axis:
        image,mask = image.transpose(1,0,2),mask.T
    # Shift the mask and material toward a shared cross section near the join.
    grid = np.arange(D, dtype='f')
    def limits(column):
        pos = np.flatnonzero(column)
        return np.array([pos[0],pos[-1]]) if len(pos)>1 else np.array([0,D-1])
    a,b = limits(mask[:,split])
    lo,hi = limits(boundary)
    delta = np.interp(grid,[lo,hi],[a-lo,b-hi]).astype('f').clip(-30,30)
    w = np.exp(-.5*((grid-split)/22)**2)
    yy = grid[:,None] + delta[:,None]*w
    xx = np.tile(grid,(D,1))
    image = cv.remap(image,xx,yy,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    mask = cv.remap(mask.astype('f'),xx,yy,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
    # Use the common seam only in the innermost few columns.
    q = np.clip(1-np.abs(grid-split)/7,0,1)
    mask = (mask*(1-q)+q*boundary[:,None])>.45
    if right:
        mask[:,:split] = False
    else:
        mask[:,split+1:] = False
    if axis:
        image,mask = image.transpose(1,0,2),mask.T
    return image,mask


def fragment(entry, flip, axis, split, right, boundary):
    image,mask = warp_fragment(entry,flip,axis,split,right,boundary)
    region = contours(mask,.78,12)
    assert region and mask.sum()>45
    # Fit local pigments. Position is excluded from palette learning.
    rgb = cv.cvtColor(image,cv.COLOR_BGR2RGB)
    rgb = cv.bilateralFilter(rgb,5,22,3)
    pix = rgb[mask].astype('f')
    cv.setRNGSeed(912)
    _,idx,clusters = cv.kmeans(pix,9,None,(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER,16,.45),
                              2,cv.KMEANS_PP_CENTERS)
    ids = np.full((D,D),255,np.uint8)
    ids[mask] = idx[:,0]
    layers = []
    for k in np.bincount(idx[:,0],minlength=9).argsort()[::-1]:
        if not layers:
            path = region
        else:
            band = cv.medianBlur((ids == k).astype('uint8'),3)
            path = contours(band,.78,7)
        if path:
            layers.append([clusters[k].round().astype(int).tolist(),path])
    return dict(id=entry['id'],ratio=round(entry['ratio'],4),layers=layers,
                mean=np.rint(pix.mean(0)).astype(int).tolist(), mass=int(mask.sum()))


def consider(group, flip):
    ms = np.stack([e['small'][:,::-1] if f else e['small'] for e,f in zip(group,flip)])
    detail = np.stack([e['detail'][:,::-1] if f else e['detail'] for e,f in zip(group,flip)])
    best = None
    for axis in range(2):
        if axis:
            ms = ms.transpose(0,2,1)
            detail = detail.transpose(0,2,1)
        mass = ms.sum((1,2))
        for x in SPLITS:
            fractions = ms[:,:,:x].sum((1,2))/mass
            if np.min(fractions)<.22 or np.max(fractions)>.78:
                continue
            strip = ms[:,:,x-1:x+2]
            common = strip.mean((0,2))
            if (common>.47).sum()<3:
                continue
            difference = strip.var(0).mean()
            busy = (detail[:,:,x-1:x+2]*strip).sum()/max(1,strip.sum())
            # Prefer matching shape and low texture at the join. Avoid a join
            # that fragments distinct stems or limbs where possible.
            transitions = np.count_nonzero(np.diff(common>.5))
            rank = (4*difference + .004*busy + .20*np.mean(abs(fractions-.50)) +
                    .012*transitions + .03*common.mean())
            if best is None or rank<best[0]:
                best = (float(rank),axis,x,common)
    return best


def prepare(bank, i):
    tex,raw,low,ratio = bank.layer(i)
    mask = resize(raw,(D,D))>127
    small = cv.resize(raw,(GRID,GRID),interpolation=cv.INTER_AREA).astype('f')/255
    im = resize(tex,(D,D))
    gray = cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype('f')
    detail = cv.resize(abs(gray-blur(gray,3)),(GRID,GRID),interpolation=cv.INTER_AREA)
    record = bank.records[i]
    return dict(id=i, image=im, mask=mask, small=small, ratio=ratio,detail=detail,
                cost=record['cost']+.003*record['rank']+.024*(len(record['polys'])-1))


def families(entries,n=2,controls=None):
    entries = [e for e in entries if e['small'].sum()>70]
    ms = np.stack([e['small'] for e in entries])
    dr = np.log([x['ratio'] for x in entries])
    quality = np.array([x['cost'] for x in entries])
    ms0 = ms.reshape(len(ms),-1)
    ms1 = ms[:,:,::-1].reshape(len(ms),-1)
    direct = ms0@ms0.T
    mirror = ms0@ms1.T
    distance = (np.diag(direct)[:,None]+np.diag(direct)[None,:]-2*np.maximum(direct,mirror))/GRID**2
    distance += .12*(dr[:,None]-dr[None,:])**2
    used = set()
    found = []
    for iteration in range(n):
        best = None
        for k in np.argsort(quality)[:18]:
            if k in used:
                continue
            nearest = [j for j in np.argsort(distance[k]+.54*quality) if j!=k and j not in used]
            ids = [k]+nearest[:3]
            if len(ids)!=4:
                continue
            group = [entries[i] for i in ids]
            flip = (mirror[k,ids]>direct[k,ids])
            match = consider(group, flip)
            if not match:
                continue
            error,axis,x,common = match
            value = quality[ids].mean()+distance[k,ids].mean()+.40*error
            if best is None or value < best[0]:
                best = value,ids,group,flip,axis,x,common
        if best is None:
            break
        _,ids,group,flip,axis,x,common = best
        split = round((x+.5)*D/GRID)
        boundary = resize(common[:,None], (1,D)).ravel()>.45
        # Disjoint fragment banks. The first output pairs the two closest candidates.
        ids2 = [0,2,1,3]
        try:
            parts = [fragment(group[j],flip[j],axis,split,r>=2,boundary) for r,j in enumerate(ids2)]
        except AssertionError:
            used.update(ids)
            continue
        found.append(dict(axis=axis,split=split,parts=parts))
        if controls is not None:
            controls.append((group,flip,axis,split,boundary))
        used.update(ids)
    return found


def main():
    bank = Generator()
    library = {}
    for name, ids in sorted(bank.groups.items()):
        group = families([prepare(bank,i) for i in ids])
        if not group:
            raise ValueError(name)
        library[name] = group
        print(name, len(group), flush=True)
    metadata = {p['id']:{k:bank.records[p['id']][k] for k in ('license','source','image','annotation')}
                for groups in library.values() for g in groups for p in g['parts']}
    Path('parts.json').write_text(json.dumps(library,separators=(',',':')))
    Path('origins.json').write_text(json.dumps(metadata,indent=1)+'\n')
    print('fragments',len(metadata),Path('parts.json').stat().st_size)


if __name__=='__main__':
    main()
