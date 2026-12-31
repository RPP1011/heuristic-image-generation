"""Development cases only. Revisit the 44 foreground omissions that motivated this test."""
from lexicon import Lexicon
from selective import Selective
from pathlib import Path
from plan import read,save,sha
from stream import encode
import sys,json

def run():
    data=read('../contour67/holdout')
    out=Path('probe')
    out.mkdir(exist_ok=True)
    save('probe/holdout',data)
    keys=read('../contour67/coverage')['background']['keys']
    details={};hashes={}
    for name,model in [('vista',Lexicon('vista')),('lexicon',Lexicon()),('selective',Selective())]:
        dest=out/'fresh'/name
        dest.mkdir(parents=True,exist_ok=True)
        details[name]={};hashes[name]={}
        for k in keys:
            q=data[int(k[:2])]
            p=model.plan(q['text'],q['seeds'][int(k[-1])])
            if name=='vista':assert not p['layers']
            b=encode(model.render(p))
            (dest/(k+'.png')).write_bytes(b)
            hashes[name][k]=[sha(b),0]
            details[name][k]=dict(kinds=[l['kind'] for l in p['layers']],bindings=p['bindings'])
    save('probe/fresh_hashes',hashes)
    save('probe/decisions',details)
    print('PROBED')
def summarize():
    d=read('probe/decisions')
    scores=read('probe/fresh_scores')
    out={}
    for m,r in d.items():
        output=[q for q in scores if q['method']==m]
        assert len(output)==len(r)==44
        out[m]=dict(filled=sum(bool(v['kinds']) for v in r.values()),
            hits=sum(q['rank']==1 for q in output),alignment=round(sum(q['align'] for q in output)/44,5))
    print(out)
    save('backtest',out)
if __name__=='__main__':
    if '--report' in sys.argv:summarize()
    else:run()
