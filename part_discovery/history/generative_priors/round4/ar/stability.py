from round4.ar import run as r
from round4.shared import grids
import numpy as np
a=r.prepare(grids('discover')[:64])
for R in [1,2,3]:
 r.R=R
 r.PARENT=[(y,x) for y in range(-R,0) for x in range(-R,R+1)]+[(0,x) for x in range(-R,0)]
 r.NP=len(r.PARENT)
 r.structure.cache_clear()
 for penalty in [2.e-6,1.e-4,1.e-3,1.e-2,.05]:
  s=r.regression(a,penalty,correct_cov=False)
  x=r.sample(s,8,289,normal=True)
  r.log(R,penalty,'std',np.round(x.std((0,1,2)),3),'maximum',abs(x).max())
