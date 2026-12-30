"""Give extra weight to poses common for one action but unusual in general."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
from fit import extract, losses

def pool(models):
    modes=[]
    for a,m in models.items():
        if a=='any':continue
        total=sum(r['n'] for r in m['modes'])
        for r in m['modes']:
            modes.append(dict(n=m['total']*r['n']/total,p=r['p']))
    return dict(modes=modes)

def main():
    with ZipFile('anno.zip') as z:
        train=list(extract(z,'train'))
        val=list(extract(z,'val'))
    data=json.loads(Path('poses.json').read_text())
    models=data['models']
    y=np.array([a for _,a,*_ in train])
    X=np.array([p for _,_,p,*_ in train])
    for a,m in models.items():
        mask=y==a
        if not mask.any():continue
        for r in m['modes']:
            d=np.linalg.norm(X-r['p'],axis=-1).mean(1)
            near=np.argsort(d)[:125]
            # Local class prevalence with eight pseudo-observations at the prior.
            ratio=(mask[near].sum()/mask.mean()+8)/133
            r['lift']=round(float(np.clip(ratio,.1,12)),4)
    Path('atlas.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    P=np.array([p for _,_,p,*_ in val])
    blind=losses(pool(models),P)
    chosen=np.array([losses(models[a],p[None])[0] for _,a,p,*_ in val])
    for m in models.values():
        for r in m['modes']:r['n']*=r.get('lift',1)
    distinct=np.array([losses(models[a],p[None])[0] for _,a,p,*_ in val])
    rng=np.random.default_rng(498)
    def report(x):
        return dict(mean=x.mean(),gap=(x-blind).mean(),
                    ci=np.percentile(rng.choice(x-blind,(5000,len(x))).mean(1),[2.5,97.5]).tolist())
    result=dict(n=len(blind),pooled=report(blind),action=report(chosen),distinct=report(distinct))
    print(result)
    Path('contrast.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
