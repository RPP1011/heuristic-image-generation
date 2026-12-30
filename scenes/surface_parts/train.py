"""Fit edge-conditioned super-resolution filters and a disjoint detail codebook."""
import base64
import json
from pathlib import Path
import sys
import time
import numpy as np
import cv2 as cv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'vector'))
from learn import Generator, prepare, families, warp_fragment

cv.setNumThreads(1)
LEVELS = (64,128,256)
RNG = np.random.default_rng(5437)


def pack(a):
    return base64.b64encode(a.tobytes()).decode('ascii')


def tiles(y):
    h,w=y.shape
    return y.reshape(h//4,4,w//4,4).transpose(0,2,1,3).reshape(-1,16)


def reduce(a,d):
    return cv.resize(a,(d,d),interpolation=cv.INTER_AREA)


def stretch(a):
    return cv.resize(a,None,fx=2,fy=2,interpolation=cv.INTER_LINEAR)


def inputs(y):
    # Each 4x4 predicted tile depends only on the 4x4 low-res neighborhood.
    pad=np.pad(y,1,mode='edge')
    blocks=np.lib.stride_tricks.sliding_window_view(pad,(4,4))[::2,::2].reshape(-1,16)
    return blocks-blocks.mean(1,keepdims=True)


def group(x):
    dx=x[:,[2,6,10,14]].sum(1)-x[:,[1,5,9,13]].sum(1)
    dy=x[:,8:12].sum(1)-x[:,4:8].sum(1)
    orientation=np.floor(np.arctan2(dy,dx)*8/np.pi+.5).astype(int)%8
    return np.where(dx*dx+dy*dy<1600,8,orientation)


def samples(bank,others):
    # Fixed, class-balanced sampling. No fitted foreground donor in this pool.
    a,b=[],[]
    for k in others:
        tex,m,_,_=bank.layer(k)
        gray=cv.cvtColor(tex,cv.COLOR_BGR2GRAY).astype('f')
        for d in LEVELS:
            mask=tiles(reduce(m,d)).mean(1)>220
            if not mask.any():
                continue
            index=RNG.choice(np.flatnonzero(mask),min(65,mask.sum()),replace=False)
            high=reduce(gray,d)
            low=reduce(high,d//2)
            a.append(inputs(low)[index])
            b.append(tiles(high-stretch(low))[index])
    return np.vstack(a),np.vstack(b)


def learn_dictionary(bank,others):
    x,y=samples(bank,others)
    labels=group(x)
    matrices=[]
    for i in range(9):
        a,b=x[labels==i].astype('d'),y[labels==i].astype('d')
        matrices.append(np.linalg.solve(a.T@a+np.eye(16)*len(a)*.5,a.T@b))
    # Share the same signed unit-RMS residual shapes across all three scales.
    rms=np.sqrt(np.mean(y*y,1))
    unit=y[rms>2]/rms[rms>2,None]
    cv.setRNGSeed(254)
    batch=unit[RNG.permutation(len(unit))[:24000]].copy()
    _,_,atoms=cv.kmeans(batch,192,None,(cv.TERM_CRITERIA_MAX_ITER,18,0.),1,cv.KMEANS_PP_CENTERS)
    atoms/=np.maximum(.001,np.sqrt(np.mean(atoms*atoms,1,keepdims=True)))
    print('tiles',len(y),'codebook',len(batch),'regressors',np.bincount(labels),flush=True)
    return np.array(matrices).round(6).tolist(),atoms


def encode(im,mask,atoms):
    # Extend from only the retained fragment. Avoid sampling discarded pixels.
    _,labels=cv.distanceTransformWithLabels((~mask).astype('uint8'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    photo=np.ascontiguousarray(im[mask][labels-1,::-1])
    gray=cv.cvtColor(photo,cv.COLOR_RGB2GRAY).astype('f')
    base=reduce(photo,32)
    levels=[]
    for d in LEVELS:
        hi=reduce(gray,d)
        diff=tiles(hi-stretch(reduce(hi,d//2)))
        ok=(tiles(reduce(mask.astype('uint8')*255,d)).max(1)>0)&(np.mean(diff*diff,1)>1)
        ids=np.flatnonzero(ok)
        score=diff[ids]@atoms.T/16
        choice=score.argmax(1)
        gain=np.clip(np.rint(2*score[np.arange(len(ids)),choice]),0,255)
        codes=np.zeros((len(diff),2),'uint8')
        codes[ids,0]=choice
        codes[ids,1]=gain
        levels.append(pack(codes))
    return dict(base=pack(base),detail=levels)


def main():
    t=time.monotonic()
    bank=Generator()
    entries={}
    vectors={}
    others=[]
    for name,ids in sorted(bank.groups.items()):
        aux=[]
        vectors[name]=families([prepare(bank,i) for i in ids],controls=aux)
        assert len(aux)==2
        selected=set()
        for family,(items,flips,axis,split,boundary) in zip(vectors[name],aux):
            for pos,part in enumerate(family['parts']):
                j=next(j for j,r in enumerate(items) if r['id']==part['id'])
                photo,m=warp_fragment(items[j],flips[j],axis,split,pos>=2,boundary)
                assert int(m.sum())==part['mass']
                entries[part['id']]=photo,m
                selected.add(part['id'])
        others.extend([k for k in ids if k not in selected][:6])
        if len(vectors)%10==0:
            print(len(vectors),'classes',time.monotonic()-t,flush=True)
    assert len(entries)==640 and len(others)==480
    assert not set(others)&set(entries)
    assert not {bank.records[i]['image'] for i in others}&{bank.records[i]['image'] for i in entries}
    Path('parts.json').write_text(json.dumps(vectors,separators=(',',':')))
    filters,atoms=learn_dictionary(bank,others)
    fields={}
    for i,(k,(im,m)) in enumerate(entries.items()):
        fields[k]=encode(im,m,atoms)
        if i%100==0:
            print('encoded',i,time.monotonic()-t,flush=True)
    info={k:{j:bank.records[k][j] for j in ('image','annotation','source','license')} for k in others}
    Path('pool.json').write_text(json.dumps(info))
    data=dict(filters=filters,atoms=atoms.round(5).tolist(),fields=fields)
    Path('textures.json').write_text(json.dumps(data,separators=(',',':')))
    print('seconds',time.monotonic()-t,flush=True)


if __name__=='__main__':
    main()
