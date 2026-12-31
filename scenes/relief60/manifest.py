"""Check plans, dimensions and digests before scoring."""
from plan import read,save,sha
from relief import METHODS
from pathlib import Path
def verify(g):
    prompts=read('holdout' if g=='fresh' else g)
    H={}
    source=read(g+'_raster')
    for m in ('raster',)+METHODS:
        z=read(g+'_'+m)
        assert len(z)==len(source)==2*len(prompts)
        H[m]={}
        for k,row in z.items():
            assert row['layers']==source[k]['layers']
            assert row['seed']==prompts[int(k[:2])]['seeds'][int(k[-1])]
            raw=Path(g,m,k+'.png').read_bytes()
            assert sha(raw)==row['sha'] and raw[16:24]==(1024).to_bytes(4,'big')*2
            H[m][k]=[row['sha'],0]
    print(g,len(H)*len(source),sum(int(bool(v['pose_removed'])) for v in source.values()))
    save(g+'_hashes',H)
if __name__=='__main__':
    for g in ('focus','fresh','natural'):verify(g)
    print('VERIFIED')