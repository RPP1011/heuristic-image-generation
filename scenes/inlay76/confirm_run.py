"""Follow-up only. Measure placement on additional spatial captions."""
from pathlib import Path
from inlay import Inlay
from route import Route
from plan import sha,read,save
from stream import encode
import json,sys,time
methods=['glaze','align','reflow','pair','reference']
def trial(m):
    engine=Route(m) if m in ('reflow','pair') else Inlay(m)
    rows={}
    out=Path('confirm/natural',m);out.mkdir(parents=True,exist_ok=True)
    for i,q in enumerate(read('confirm')):
        for j,seed in enumerate(q['seeds']):
            k=f'{i:02d}-{j}'
            t=time.perf_counter()
            p=engine.plan(q['text'],seed)
            b=encode(engine.render(p));(out/(k+'.png')).write_bytes(b)
            rows[k]=dict(sha=sha(b),seed=seed,seconds=time.perf_counter()-t,route=p.get('route'),
                direction=p.get('direction'),layers=[[l['word'],l['kind'],l['x'],l['y'],l['extent']] for l in p['layers']])
    save('confirm/'+m,rows)
    print(m,len(rows))
def merge():
    logs=list(map(json.loads,Path('confirm/natural.jsonl').read_text().splitlines()))
    assert len(logs)==64
    rows={m:read('confirm/'+m) for m in methods[:-1]}
    rows['reference']={f'{i//2:02d}-{i%2}':v for i,v in enumerate(logs)}
    for m,items in rows.items():
        assert len(items)==64
        for k,r in items.items():
            b=Path('confirm/natural',m,k+'.png').read_bytes()
            assert b[16:24]==(1024).to_bytes(4,'big')*2
            assert sha(b)==r['sha'] and r['seed']==read('confirm')[int(k[:2])]['seeds'][int(k[-1])]
            if m=='reference':assert r['index']==int(k[:2])
            if m in ('pair','reflow') and not r.get('route'):assert r['sha']==rows['align'][k]['sha']
    save('confirm/natural_hashes',{m:{k:[v['sha'],0] for k,v in items.items()} for m,items in rows.items()})
    save('confirm_rows',rows)
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:trial(sys.argv[1])
