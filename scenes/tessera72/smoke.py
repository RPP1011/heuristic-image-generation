from tessera import *
from stream import encode
from plan import read,sha
import sys
for m in sys.argv[1:] or METHODS:
    e=engine(m)
    for g,i in [('natural',0),('natural',37),('holdout',0),('holdout',39),('holdout',92)]:
        r=read(g)[i]
        p=e.plan(r['text'],r['seeds'][0])
        b=encode(e.render(p))
        assert b[16:24]==(1024).to_bytes(4,'big')*2
        print(m,g,i,sha(b)[:12],[q['kind'] for q in p['layers']],flush=True)
    assert 'torch' not in sys.modules
print('SMOKE')
