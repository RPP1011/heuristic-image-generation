"""Compare generated canonical surfaces with all nine registered class sources."""
from pathlib import Path
import json,gzip
from PIL import Image
import numpy as np
MODES=['photo','tone','shuffle','vote','sample','primary']

def standardized(x):
    a=x-x.mean(axis=-1,keepdims=True)
    sd=np.sqrt(np.mean(a*a,axis=-1))
    return a/np.maximum(1e-6,sd[...,None]),sd

def blocks(x,stride=16):
    z=np.lib.stride_tricks.sliding_window_view(x,(16,16),axis=(-2,-1))
    return z[...,::stride,::stride,:,:].reshape(*x.shape[:-2],-1,256)

def main():
    db=json.loads(Path('views.json').read_text())
    results=[]
    for j,name in enumerate(sorted(db['catalog'])):
        views=[];candidates=[]
        for v in range(3):
            rgba=np.asarray(Image.open(f'isolated/{j:02d}-{v}-strip.png').convert('RGBA'))
            mask=rgba[:,:256,3]==255
            added=np.asarray(Image.open(f'primary/isolated/{j:02d}-{v}-strip.png').convert('RGBA'))
            assert np.array_equal(added[:,:1024],rgba[:,:1024])
            rgba=np.concatenate([rgba,added[:,1024:1280]],axis=1)
            gray=rgba[:,256:,:3].astype('f')@np.array([.299,.587,.114],dtype='f')
            tiles=np.stack(np.split(gray,9,axis=1))
            # All three registered sources with the same view's contour.
            donor=blocks(tiles[:3],8)[:,blocks(mask,8).all(-1),:].reshape(-1,256)
            candidates.append(donor)
            views.append((mask,tiles))
        pool,psd=standardized(np.concatenate(candidates))
        pool=pool[psd>=4]
        for v,(mask,tiles) in enumerate(views):
            X=blocks(tiles)[:,blocks(mask).all(-1)]
            q,sd=standardized(X)
            # Use the same target patches in all arms. Report coverage separately.
            idx=(sd[:3].max(0)>=4)&(sd[3:]>=4).all(0)
            z=q[:,idx]
            original=z[:3]
            recon=z[3:]
            same=((recon[:,None]*original[None,:]).mean(-1) * (sd[None,:3,idx]>=4)).max(1)
            best=(recon@pool.T/256).max(-1) if idx.any() else np.empty((6,0))
            y,_=standardized(tiles[:,mask])
            score=(y[3:]@y[:3].T/mask.sum()).max(1)
            for k,m in enumerate(MODES):
                results.append(dict(name=name,view=v,method=m,whole=float(score[k]),
                 inside=int(X.shape[1]),textured=int((sd[k+3]>=4).sum()),
                 same=same[k].round(4).astype(float).round(4).tolist(),best=best[k].round(4).astype(float).round(4).tolist()))
    Path('patches.json.gz').write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0))
    report()
def report():
    rows=json.loads(gzip.decompress(Path('patches.json.gz').read_bytes()))
    summary={}
    for mode in MODES:
        chunk=[r for r in rows if r['method']==mode]
        s=np.concatenate([r['same'] for r in chunk])
        b=np.concatenate([r['best'] for r in chunk])
        assert len(chunk)==237 and np.all(s<=b+.0002)
        summary[mode]=dict(common=len(s),eligible=sum(r['inside'] for r in chunk),
              textured=sum(r['textured'] for r in chunk),whole_median=float(np.median([r['whole'] for r in chunk])),
              same_median=float(np.median(s)),best_median=float(np.median(b)),
              same={str(k):float((s>=k).mean()) for k in (.8,.9,.95,.98)},
              best={str(k):float((b>=k).mean()) for k in (.8,.9,.95,.98)})
        print(mode,summary[mode])
    Path('reuse.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
