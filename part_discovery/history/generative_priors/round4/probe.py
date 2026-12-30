"""Cross-score equal-density controls before and after forcing valid pixel inputs."""
from round4.evaluate import model,grids,ROOT,again,render,byte
from round4 import scramble
import numpy as np,json
def score(x):
    return {k:model(k).bits(model(k).load(),x) for k in ('mixture','ar','tree')}
def compare(ref,x):
    out={}
    for k in ref:
        d=x[k]-ref[k]
        out[k]={'delta':float(d.mean()),'half95':float(1.96*d.std(ddof=1)/len(d)**.5),
            'higher_loss':int((d>1e-7).sum()),'tied':int((abs(d)<=1e-7).sum()),'per_image_delta':d.tolist()}
    return out
def main():
    x=grids('validate').astype('d')
    s=np.load(ROOT/'scale.npz')
    def project(y):
        return (np.stack([again(byte(render(a))) for a in y])-s['mean'])/s['std']
    raw=score(x);projected=score(project(x))
    info={}
    for name in ('mixture','ar'):
        m=model(name)
        y=getattr(scramble,name)(m,m.load(),x,np.random.default_rng(4493))
        info[name]={'direct':compare(raw,score(y)),'after_rgb':compare(projected,score(project(y)))}
        for mode,stats in info[name].items():
            print(name,mode,{k:(round(a['delta'],5),a['higher_loss'],a['tied']) for k,a in stats.items()},flush=True)
    (ROOT/'probe.json').write_text(json.dumps(info,indent=1))
if __name__=='__main__':main()
