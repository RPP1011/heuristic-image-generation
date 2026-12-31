from enact import engine,METHODS
from plan import read,sha
from stream import encode
import sys
for m in METHODS:
    e=engine(m)
    for idx in [0,1,32,33,48]:
        q=read('focus')[idx]
        p=e.plan(q['text'],q['seeds'][0])
        image=encode(e.render(p))
        print(m,idx,[l['kind'] for l in p['layers']],p['changes81'].get('actors'),p['changes81'].get('edge',{}).get('relation'),sha(image)[:8],flush=True)
assert not any(m in sys.modules for m in ('torch','diffusers','open_clip'))
print('SMOKE')
