"""Build color regions and a category-disjoint vocabulary of residual patterns."""
import base64,ctypes,gzip,io,json,tarfile
from pathlib import Path
import numpy as np
from PIL import Image

N=144
K=384
def packed(p):
    return tarfile.open(fileobj=io.BytesIO(b''.join(f.read_bytes() for f in sorted(Path(p).glob('*.chunk')))))
def decode(s):return Image.open(io.BytesIO(base64.b64decode(s)))
def encode(a):
    buf=io.BytesIO()
    Image.fromarray(a).save(buf,'PNG',compress_level=7)
    return base64.b64encode(buf.getvalue()).decode()
def b64(a):return base64.b64encode(a.tobytes()).decode()
def sources():
    with packed('../views/checkpoint') as a:views=json.load(a.extractfile('views.json'))
    with packed('../structure/checkpoint') as a:parts=json.load(a.extractfile('atlas_parts.json'))
    for i,(name,cat) in enumerate(sorted(views['catalog'].items())):
        for j,r in enumerate(cat['contrast']):
            if name in parts:
                o=parts[name][j]
                ids=o['ids'][:3]
                strip=decode(o['whole'])
            else:
                o=views['bank'][r['key']]
                mat=views['materials'][o['id']]
                ids=[m['source'] for m in mat['matches']]
                strip=decode(mat['strip'])
            h=strip.height
            tiles=np.stack([np.asarray(strip.crop((t*h,0,(t+1)*h,h)).convert('RGB').resize((N,N),Image.Resampling.LANCZOS)) for t in range(3)])
            mask=np.uint8(np.asarray(decode(o['alpha']).getchannel('A').resize((N,N)))>=32)
            yield i%2,name,o,ids,tiles,mask
def blocks(y):return y.reshape(24,6,24,6).transpose(0,2,1,3).reshape(-1,36)
def unblocks(v):return v.reshape(24,24,6,6).transpose(0,2,1,3).reshape(N,N)
def means(labels,tiles):
    w=np.bincount(labels.ravel()).clip(1)
    palette=[]
    for image in tiles:
        colors=np.stack([np.bincount(labels.ravel(),image[:,:,c].ravel())/w for c in range(3)],1)
        palette.append(colors.round().astype('uint8'))
    return np.stack(palette)
def fit_one(row,ward):
    fold,name,o,ids,tiles,m=row
    y,x=np.indices(m.shape)
    grid=((y//6)*24+(x//6)+1)*m
    budget=len(np.unique(grid))-1
    lab=np.zeros_like(m,np.int32)
    n=ward(N,N,tiles[0].ctypes.data,m.ctypes.data,float(o['ratio']),budget,lab.ctypes.data)
    assert n==budget and lab.max()==budget and np.array_equal(lab!=0,m)
    p=means(lab,tiles)
    # Store one grid palette for the anchor control. Occupied labels equal the Ward budget.
    g=means(grid,tiles[:1])[0]
    anchor=tiles[0].astype('f')
    err=(anchor-p[0,lab])*m[:,:,None]
    residual=blocks(err@np.array([.25,.5,.25],dtype='f'))
    image=np.zeros((N,N,3),np.uint8)
    image[:,:,0]=lab%256
    image[:,:,1]=lab//256
    record=dict(name=name,fold=fold,sources=ids,count=n,labels=encode(image),palette=b64(p),grid=b64(g))
    return o['id'],record,residual,lab,anchor,g[grid]
def learn(a,seed):
    rng=np.random.default_rng(seed)
    norms=np.linalg.norm(a,axis=1)
    x=a[norms>16]/norms[norms>16,None]
    x=x[rng.choice(len(x),min(18000,len(x)),replace=False)]
    centers=x[rng.choice(len(x),K,replace=False)].copy()
    for _ in range(12):
        hit=np.argmax(x@centers.T,axis=1)
        sums=np.zeros_like(centers)
        np.add.at(sums,hit,x)
        centers=sums/np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1e-6)
    return np.rint(127*centers).astype('int8')
def main():
    ward=ctypes.CDLL('./ward.so').partition_rgb
    ward.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_double,ctypes.c_int,ctypes.c_void_p]
    rows=[]
    for r in sources():
        rows.append(fit_one(r,ward))
        if len(rows)%30==0:print(len(rows),flush=True)
    assert len(rows)==237
    db={'patterns':[],'items':{}}
    checks={}
    for fold in [0,1]:
        src=[t for t in rows if t[1]['fold']!=fold]
        dest=[t for t in rows if t[1]['fold']==fold]
        assert not {r[1]['name'] for r in src}&{r[1]['name'] for r in dest}
        vocab=learn(np.concatenate([t[2] for t in src]),791+fold)
        db['patterns'].append(b64(vocab))
        centers=vocab.astype('f')/127
        for k,r,v,lab,a,g in dest:
            dots=v@centers.T
            idx=dots.argmax(1)
            gain=np.clip(np.rint(dots.max(1)/2),0,255).astype('uint8')
            r.update(codes=b64(idx.astype('<u2')),gain=b64(gain))
            db['items'][k]=r
            pal=np.frombuffer(base64.b64decode(r['palette']),np.uint8).reshape(3,-1,3)[0]
            z=pal[lab].astype('f')
            detail=np.clip(z+unblocks(centers[idx]*gain[:,None]*2)[:,:,None],0,255)
            checks[k]=dict(category=r['name'],count=r['count'],**{
                n:round(float(np.abs((a-t)[lab>0]).mean()),4) for n,t in [('grid',g),('regions',z),('detail',detail)]})
    assert len(db['items'])==237
    raw=json.dumps(db,separators=(',',':')).encode()
    compressed=gzip.compress(raw,compresslevel=6,mtime=0)
    dest=Path('checkpoint')
    dest.mkdir(exist_ok=True)
    for j,i in enumerate(range(0,len(compressed),490000)):
        (dest/f'r{j:02d}.chunk').write_bytes(compressed[i:i+490000])
    assert b''.join(p.read_bytes() for p in sorted(dest.glob('*.chunk')))==compressed
    Path('fit.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(len(raw),len(compressed),{k:np.mean([r[k] for r in checks.values()]) for k in ['grid','regions','detail']})
if __name__=='__main__':main()
