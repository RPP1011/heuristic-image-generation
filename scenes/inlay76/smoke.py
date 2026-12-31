from inlay import *
from pieces import programs,families
from plan import read,sha
from stream import encode
def smoke():
    for lab,views in programs().items():
        assert len(views)>=1
        for view,parts in views.items():
            assert 0<len(parts)<=64
            for x,y,w,h,b,g,r,k in parts:assert 0<=k<1024 and x+w<=144 and y+h<=144
    for m in METHODS:
        e=Inlay(m)
        for q in [read('holdout')[0],read('natural')[12]]:
            p=e.plan(q['text'],q['seeds'][0])
            im=e.render(p)
            assert im.shape==(1024,1024,3) and im.dtype==np.uint8
            print(q['text'],m,[(l['kind'],l.get('program',{}).get('first')) for l in p['layers']],sha(encode(im))[:10],flush=True)
    print('SMOKE')
if __name__=='__main__':smoke()
