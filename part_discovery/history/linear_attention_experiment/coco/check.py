"""Audit the saved predictions and conditional paired intervals."""
import numpy as np, json
from scipy.stats import binomtest
rng=np.random.default_rng(503)
m=np.load('metrics.npz')
a=np.load('generation.npz')
score=(-10*np.log10(m['mse'])).mean(0).T
n=len(a['local'])
summary=dict(ntrain=int(m['ntrain']),nvalidation=len(score),ndraws=n)
for i,k in enumerate(['local','uniform','attention','gaussian']):
    y=np.arange(n)%16
    correct=a[k]==y
    att=a['attention']==y
    w,l=(att&~correct).sum(),(~att&correct).sum()
    z=summary[k]=dict(hits=int(correct.sum()),wins=int(w),losses=int(l),p=binomtest(w,w+l).pvalue if w+l else 1.)
    if i<3:
        deltas=score[:,2]-score[:,i]
        z.update(psnr=float(score[:,i].mean()),delta_ci=np.percentile(deltas[rng.integers(0,len(score),size=(5000,len(score)))].mean(1),[2.5,97.5]).tolist())
real=a['real_pred']==a['real_label']
summary.update(real=int(real.sum()),total=len(real))
print(summary)
open('audit.json','w').write(json.dumps(summary,indent=2))
