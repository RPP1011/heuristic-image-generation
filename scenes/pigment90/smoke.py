import cv2 as cv,numpy as np,time,sys
from trial import draw
from paint import render,encode
from choose import database
from arrange import arrange,ARMS
from plan import read
e=database()
out=[]
for i,s in enumerate(['a red car and a blue truck','a blue car and a red truck','a wooden chair and a metallic clock','A purple umbrella beside a yellow suitcase.','A woman riding a horse on a country path.','Two black dogs run through a snowy field.']):
    t=time.perf_counter()
    p=e.plan(s,2313+i)
    print(i,[(q['kind'],q['source']) for q in p['layers']],time.perf_counter()-t,flush=True)
    row=[]
    for m in ARMS:
        a=draw(s,2313+i,m);pic=render(a)
        row.append(cv.resize(pic,(194,194),interpolation=cv.INTER_AREA))
    out.append(np.hstack(row))
cv.imwrite('test.jpg',np.vstack(out))
assert not any(m in sys.modules for m in ('torch','sklearn','open_clip','diffusers'))
print('SMOKE')
