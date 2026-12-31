from glaze import *
from plan import read,sha
from stream import encode
def test():
    assert len(index())==852
    print('aliases',len(vocab()))
    assert scan('a blue whale')[0]['tone']=='blue'
    assert len(model('Animals & Nature'))==10
    e=Glaze()
    for t in ['a whale','a whale and a shark','two red balloons','a cat on a bench']:
        p=e.plan(t,893)
        print(t,[l['kind'] for l in p['layers']],flush=True)
        if t=='two red balloons':assert len(p['layers'])==2
        im=e.render(p)
        assert im.shape==(1024,1024,3)
    for i in [0,8]:
        q=read('natural')[i]
        for m in METHODS:
            e=Glaze(m)
            p=e.plan(q['text'],q['seeds'][0])
            b=encode(e.render(p))
            print(m,q['text'],[l['kind'] for l in p['layers']],sha(b)[:12],flush=True)
    print('SMOKE')
if __name__=='__main__':test()
