"""Post hoc spatial diagnostic. Group by pixel distance to the nearest mask edge."""
from round3.expand.run import ROOT,NAMES,np,json
from round3.shared import target

def depth():
    y,x=np.mgrid[:36,:36]
    d=np.minimum.reduce([y,x,35-y,35-x])
    out={}
    for split in ['predictions','confirm']:
        with np.load(ROOT/(split+'.npz')) as f:
            t=np.stack([target(int(i))[y:y+36,x:x+36] for i,y,x in f['cases']]).astype('f')
            error={k:np.mean((t-f[k].astype('f'))**2,axis=3) for k in NAMES}
            out[split]={}
            for lo in [0,6,12]:
                keep=(d>=lo)&(d<lo+6)
                ps={k:10*np.log10(255**2/np.maximum(e[:,keep].mean(1),1.e-9)) for k,e in error.items()}
                diff=ps['primary']-ps['baseline71']
                r=dict(mean_rgb_psnr={k:float(p.mean()) for k,p in ps.items()},
                       primary_minus_baseline=float(diff.mean()),half95=float(1.96*diff.std(ddof=1)/len(t)**.5))
                out[split][f'{lo}-{lo+5}']=r
                print(split,lo,r)
    (ROOT/'depth.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':depth()
