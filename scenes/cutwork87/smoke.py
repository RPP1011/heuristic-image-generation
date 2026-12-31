import cv2 as cv,numpy as np,time,sys
from paint import render,encode
from choose import database
from arrange import arrange,ARMS
from plan import read
e=database()
out=[]
for i,s in enumerate(['A woman riding a horse on a country path.','A white dog chasing a ball on green grass.','A man riding a bicycle through a forest.','A yellow train on a track at a station.','Two sheep in front of a cow in a meadow.','A bowl of fruit on a kitchen table.']):
    t=time.perf_counter()
    p=e.plan(s,2313+i)
    print(i,[(q['kind'],q['source']) for q in p['layers']],time.perf_counter()-t,flush=True)
    row=[]
    for m in ARMS:
        a=arrange(e.plan(s,2313+i,False) if m=='unfiltered' else p,m);pic=render(a)
        row.append(cv.resize(pic,(194,194),interpolation=cv.INTER_AREA))
    out.append(np.hstack(row))
cv.imwrite('test.jpg',np.vstack(out))
assert not any(m in sys.modules for m in ('torch','sklearn','open_clip','diffusers'))
print('SMOKE')
