"""Learn overlapping multiscale luminance atoms on disjoint object classes."""
from pathlib import Path
import base64,json
import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans

cv2.setNumThreads(1)
SIZES=(32,64,128)
def encode(x):return base64.b64encode(x.tobytes()).decode()
def decode(x):return cv2.imdecode(np.frombuffer(base64.b64decode(x),np.uint8),-1)
def resize(a,n):return cv2.resize(a,(n,n),interpolation=cv2.INTER_LINEAR)
def blocks(a):
    b=np.pad(a,((4,4),(4,4)),mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(b,(8,8))[::4,::4].reshape(-1,64)

def split(view,alpha):
    # Replicated edge color outside the visible outline is supplied by registration.
    rgb=cv2.resize(view,(128,128),interpolation=cv2.INTER_AREA).astype('f')
    low=cv2.resize(rgb,(16,16),interpolation=cv2.INTER_AREA)
    y=rgb@np.array([.299,.587,.114],dtype='f')
    last=cv2.resize(y,(16,16),interpolation=cv2.INTER_AREA)
    samples=[];cover=[]
    for size in SIZES:
        band=cv2.resize(y,(size,size),interpolation=cv2.INTER_AREA)
        samples.append(blocks(band-resize(last,size)))
        cover.append(blocks(resize(alpha,size)).mean(1))
        last=band
    x=np.concatenate(samples)
    amp=np.sqrt((x*x).mean(1))
    return low,x/np.maximum(.5,amp[:,None]),amp,np.concatenate(cover)

def dictionary(rows,rng):
    parts=[];source=[]
    for name,x in rows:
        ok=np.flatnonzero((x[2]>3)&(x[3]>.6))
        if len(ok)==0:continue
        pick=rng.choice(ok,size=min(350,len(ok)),replace=False)
        parts.append(x[1][pick]);source.extend([name]*len(pick))
    pool=np.concatenate(parts)
    fit=MiniBatchKMeans(n_clusters=256,batch_size=3072,n_init=3,random_state=149,
                        max_iter=55,reassignment_ratio=.002).fit(pool)
    tally=[set() for _ in range(256)]
    for tag,idx in zip(source,fit.labels_):tally[idx].add(tag)
    # Disallow a single-category motif, even in the opposite fold.
    ids=[i for i,v in enumerate(tally) if len(v)>=4]
    code=fit.cluster_centers_[ids]
    code/=np.maximum(1e-5,np.sqrt((code*code).mean(axis=1,keepdims=True)))
    pixels=np.clip(np.rint(code*32),-127,127).astype('int8')
    code=pixels.astype('f')/32
    neighbors=np.argsort(-(code@code.T),axis=1)[:,:6]
    return dict(n=len(code),atoms=encode(pixels),near=neighbors.tolist(),
                classes=[len(tally[i]) for i in ids],samples=len(pool)),code

def program(trio,code):
    colors,x,amps,cov=[np.stack(z) for z in zip(*trio)]
    # Weighted color consensus, 16x16 RGB quantized to five bits per channel.
    base=np.average(colors,axis=0,weights=[.5,.25,.25])
    base=np.clip(np.rint(base/8)*8,0,255).astype('uint8')
    # Fit each overlapping block to the observed edge direction most supported
    # by the three sources. Strong isolated edges survive with lower contrast.
    weights=np.array([.46,.29,.25],dtype='f')[:,None]
    signals=x*np.sqrt(amps[:,:,None]+1)
    vote=(signals*weights[:,:,None]).sum(0)
    scores=vote@code.T
    atom=scores.argmax(1).astype('uint8')
    strength=(amps*weights).sum(0)
    agreement=(scores.max(1)/64)/np.maximum(1,(np.sqrt(amps+1)*weights).sum(0))
    amplitude=strength*(.68+.95*np.clip(agreement,0,1))
    live=(cov[0]>.015)&(amplitude>1.25)
    # A second atom and scale per cell provide source-independent detail choices.
    arg=(x[0]@code.T).argmax(1).astype('uint8')
    packed=np.column_stack([atom,np.clip(np.rint(amplitude*2),0,255),arg]).astype('uint8')
    packed[~live]=0
    return dict(colors=encode(base),stream=encode(packed),active=int(live.sum()))

def main():
    db=json.loads(Path('views.json').read_text())
    refs=json.loads(Path('credits.json').read_text())
    catalog=db['catalog']
    names=sorted(catalog)
    rng=np.random.default_rng(2767);rng.shuffle(names)
    group={k:i%2 for i,k in enumerate(names)}
    triples={};photos={};used=[set(),set()]
    for name in names:
        for row in catalog[name]['contrast']:
            key=row['key'];rec=db['materials'][key]
            ims=decode(rec['strip'])[:,:,::-1]
            mask=decode(db['bank'][key]['alpha'])[:,:,3].astype('f')/255
            triples[key]=(name,[split(tile,mask) for tile in np.split(ims,3,axis=1)])
            photos[key]=[refs[r['source']]['image_id'] for r in rec['matches']]
            used[group[name]].update(photos[key])
    print('views',len(triples),'overlap',len(used[0]&used[1]),flush=True)
    book=[];programs={};audit=[]
    for k in (0,1):
        pool=[];files=set();sources=[]
        for key,(name,trio) in triples.items():
            if group[name]==k:continue
            for i,x in enumerate(trio):
                photo=photos[key][i]
                if photo in used[k]:continue
                files.add(photo);sources.append(db['materials'][key]['matches'][i]['source'])
                pool.append((name,x))
        assert not files&used[k] and all(group[name]!=k for name,x in pool)
        meta,code=dictionary(pool,rng)
        print(k,meta['n'],meta['samples'],min(meta['classes']),flush=True)
        meta['sources']=sorted(set(sources))
        book.append(meta)
        audit.append(dict(target=sorted(s for s in names if group[s]==k),
            training=sorted(set(name for name,x in pool)),photos=sorted(files),
            target_photos=sorted(used[k]),min_classes=min(meta['classes']),atoms=meta['n'],samples=meta['samples']))
        for key,(name,trio) in triples.items():
            if group[name]==k:programs[key]=dict(book=k,**program(trio,code))
    assert len(programs)==237
    Path('glyphs.json').write_text(json.dumps(dict(book=book,programs=programs),separators=(',',':'))+'\n')
    Path('folds.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':main()
