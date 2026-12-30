from evaluate import *
allresults=[]
t0=time.monotonic()
for i,(c,k) in enumerate(styles()):
 a,b,r=run(c,k,maps[f'{c}_{k}'],345921+i,refresh=True)
 allresults.append(a)
 if i%20==0:print(i,time.monotonic()-t0,flush=True)
np.savez_compressed('refresh.npz',delta=allresults)
