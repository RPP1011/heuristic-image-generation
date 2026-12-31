from grip import *
from stream import encode
from plan import sha
import sys
base=Grip('joint');old={}
for m in METHODS:
    e=Grip(m)
    for g,i in [('natural',2),('natural',26),('holdout',19),('holdout',80)]:
        r=read(g)[i]
        p=e.plan(r['text'],r['seeds'][0])
        b=encode(e.render(p))
        assert b[16:24]==(1024).to_bytes(4,'big')*2
        print(m,g,i,p.get('grip',{}).get('role'),sha(b)[:12],flush=True)
        restore(p)
        if m=='joint':old[g,i]=b
        elif m=='framed':assert encode(e.render(p))==old[g,i]
    assert 'torch' not in sys.modules
print('SMOKE')
