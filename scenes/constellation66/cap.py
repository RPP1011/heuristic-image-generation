"""Exploratory follow-up. Keep the proposed centers but cap each extent at the original."""
from constellation import Constellation,move
from plan import read,save,sha
from stream import encode
from pathlib import Path
import resource,sys,time
class Cap(Constellation):
    def __init__(self):super().__init__('guard')
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method66']='cap'
        r=p.get('layout')
        if not r:return p
        r['uncapped']=r['final'];r['final']=[]
        for q,b,o in zip(p['layers'],r['uncapped'],r['old']):
            x,y,d=b
            # For actor scenes keep large props behind the figure even after shrinking.
            minimum=.32 if 'figure' not in q and d>=.32 and any('figure' in t for t in p['layers']) else 0.
            v=[x,y,max(minimum,min(o[2],d))]
            if v!=b:move(q,v)
            r['final'].append(v)
        return p
def run(g):
    e=Cap()
    out=Path(g,'cap');out.mkdir(exist_ok=True,parents=True)
    rows={};h={};baseline=read(g+'_guard')
    for i,row in enumerate(read('holdout' if g=='fresh' else g)):
        for j,seed in enumerate(row['seeds']):
            k=f'{i:02d}-{j}';p=e.plan(row['text'],seed)
            raw=encode(e.render(p))
            (out/(k+'.png')).write_bytes(raw)
            q=p.get('layout')
            if q:
                assert q['uncapped']==baseline[k]['layout']['final']
                assert all(a[:2]==b[:2] and a[2]<=b[2] for a,b in zip(q['final'],q['uncapped']))
            if not q or q['final']==q['uncapped']:assert sha(raw)==baseline[k]['sha']
            h[k]=[sha(raw),0]
            rows[k]=dict(sha=sha(raw),layers=[[l['kind'],l['x'],l['y'],l['extent']] for l in p['layers']])
    save(g+'_cap',rows)
    save(g+'_cap_hashes',dict(cap=h))
    print(g,'CAPPED')
if __name__=='__main__':run(sys.argv[1])
