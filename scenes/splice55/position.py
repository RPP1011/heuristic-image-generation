"""Estimate relative size and center offsets using only train boxes. No scene photos."""
from plan import read,save
from collections import defaultdict
import numpy as np
import itertools
def fit():
    # Quantiles for ordered pairs of prominent categories within each training image.
    data=defaultdict(list)
    for scene in read('../motif/labels').values():
        for (a,(x,y,w,h)),(b,(u,v,f,g)) in itertools.permutations(scene.items(),2):
            r,s=max(w,h),max(f,g)
            if min(r,s)<.045:continue
            data[a+'|'+b].append([abs(x-u),v-y,np.log(s/r)])
    save('position',{k:dict(n=len(v),q=np.quantile(np.array(v),[.25,.5,.75],axis=0).round(5).tolist())
                     for k,v in data.items() if len(v)>=10})
if __name__=='__main__':fit()
