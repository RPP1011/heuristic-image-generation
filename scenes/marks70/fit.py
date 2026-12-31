"""Fit a common stroke alphabet and a conditional two-level surface grammar."""
from marks import *
from relief import Library
from plan import save
from zipfile import ZipInfo,ZipFile,ZIP_DEFLATED
rng=np.random.default_rng(70145)

def source(lib,key):
    m=paths(lib.get(key)['outline'])>0
    x=extend(photo(photograph(key)),m)
    grid=cv.resize(x,(12,12),interpolation=cv.INTER_AREA).round().astype('uint8')
    err=cv.cvtColor(x-zoom(grid.astype('f'),192),cv.COLOR_BGR2GRAY)
    return grid,err,m
def smaller(x):return cv.resize(x,(96,96),interpolation=cv.INTER_AREA)
def unit(x):return x/np.maximum(1.e-5,np.sqrt(np.mean(x*x,axis=1,keepdims=True)))
def alphabet(lib,ids):
    examples=[]
    for key in ids:
        _,e,m=source(lib,key)
        low=smaller(e)
        for a,b in [(low,smaller(m.astype('f'))),(e-zoom(low,192),m)]:
            x=tiles(a)
            use=np.flatnonzero((tiles(b).mean(1)>.4)&(np.mean(x*x,axis=1)>16))
            if len(use):examples.append(x[rng.choice(use,min(len(use),18),replace=False)])
    x=unit(np.concatenate(examples))
    d=x[rng.choice(len(x),256,replace=False)]
    for j in range(16):
        label=np.concatenate([np.argmax(x[i:i+4096]@d.T,axis=1) for i in range(0,len(x),4096)])
        sums=np.zeros_like(d,dtype='float64')
        np.add.at(sums,label,x)
        valid=np.bincount(label,minlength=256)>0
        d[valid]=unit(sums[valid]).astype('f')
    print('TRAINED',len(x),flush=True)
    return np.clip(np.rint(d*32),-127,127).astype('int8'),len(x)
def match(x,mask,d):
    x=tiles(x)
    norm=np.sqrt(np.sum(d*d,axis=1))
    weights=x@(d/norm[:,None]).T
    c=np.argmax(weights,axis=1)
    amplitude=np.rint(weights[np.arange(len(x)),c]/norm[c])
    amplitude[(tiles(mask).max(1)==0)|(amplitude<2)]=0
    c[amplitude==0]=0
    return np.stack([c,np.clip(amplitude,0,255)],1).astype('uint8')

def fit():
    lib=Library()
    ids=sorted({int(i) for views in lib.db.values() for v in views for i in v['samples']})
    raw,n=alphabet(lib,ids)
    d=book(raw.tobytes())
    counts=np.zeros(256,'i')
    examples=[]
    with ZipFile('patterns.zip','w') as z:
        def put(name,x):
            z.writestr(ZipInfo(name),x,compress_type=ZIP_DEFLATED,compresslevel=7)
        put('book.bin',raw.tobytes())
        for index,key in enumerate(ids):
            grid,e,m=source(lib,key)
            c=match(smaller(e),smaller(m.astype('f')),d)
            f=match(e-zoom(apply(d,c,12),192),m,d)
            for a in (c,f):
                counts+=np.bincount(a[a[:,1]>0,0],minlength=256).astype('i')
            put(str(key)+'.bin',grid.tobytes()+c.tobytes()+f.tobytes())
            keep=tiles(smaller(m.astype('f'))).mean(1)>.25
            group=np.where(c[:,1]>0,c[:,0].astype('i'),256)
            y=f.reshape(12,2,12,2,2).transpose(0,2,1,3,4).reshape(144,4,2).copy()
            y[:,:,1]=np.clip(np.rint(y[:,:,1]*32./(c[:,1,None].astype('f')+6)),0,255)
            examples.append((group[keep],y[keep]))
            if index%500==0:print('FIT',index,flush=True)
        g=np.concatenate([a for a,b in examples])
        y=np.concatenate([b for a,b in examples])
        child=np.zeros((257,4,128,2),'uint8')
        frequencies=np.bincount(g,minlength=257)
        for i in range(257):
            rows=y[g==i] if frequencies[i] else y
            for j in range(4):child[i,j]=rows[rng.integers(len(rows),size=128),j]
        put('child.bin',child.tobytes())
    save('fit_stats',dict(objects=len(ids),groups=len(lib.db),training_tiles=n,
        usage=counts.tolist(),parents=frequencies.tolist()))
    print('FITTED',len(ids),counts.min(),frequencies.min())
if __name__=='__main__':fit()
