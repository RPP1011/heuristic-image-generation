"""Additional comparison with all methods and the visibility rule fixed."""
from plan import read,save,sha
from scope import Scope,ARMS
from space import Space
from pathlib import Path
from stream import encode
import resource,sys,json,time
def render(m):
    e=Space() if m=='space' else Scope(m)
    d=Path('confirm',m);d.mkdir(parents=True,exist_ok=True)
    rows={}
    for i,q in enumerate(read('confirm')):
        for j,s in enumerate(q['seeds']):
            start=time.perf_counter()
            k=f'{i:02d}-{j}'
            p=e.plan(q['text'],s)
            b=encode(e.render(p))
            (d/(k+'.png')).write_bytes(b)
            ms=(time.perf_counter()-start)*1000
            rows[k]=dict(seed=s,sha=sha(b),ms=round(ms,3),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                terms=[l.get('scope') for l in p['layers']],operator=p.get('operator'),
                layers=[{f:l[f] for f in ('donors','tone','kind','images','x','y','extent')} for l in p['layers']])
    save('confirm_'+m,rows)
    print('complete',m)
def verify():
    data={}
    rows=read('confirm')
    h={}
    for m in [*ARMS,'space','reference']:
        if m=='reference':
            lines=Path('confirm.jsonl').read_text().splitlines()
            data[m]={f'{i//2:02d}-{i%2}':json.loads(t) for i,t in enumerate(lines)}
        else:data[m]=read('confirm_'+m)
        assert len(data[m])==len(rows)*2
        h[m]={}
        for k,v in data[m].items():
            i=int(k[:2])
            assert rows[i]['seeds'][int(k[-1])]==v['seed']
            if m=='reference':assert v['index']==i
            if m in ['space','link']:
                assert [q['donors'] for q in v['layers']]==[q['donors'] for q in data['bound'][k]['layers']]
            b=Path('confirm',m,k+'.png').read_bytes()
            assert b[16:24]==(1024).to_bytes(4,'big')*2 and sha(b)==v['sha']
            h[m][k]=[v['sha'],0]
    save('confirmation/focus_hashes',h)
    print('VERIFIED')
if __name__=='__main__':
    if len(sys.argv)>1:render(sys.argv[1])
    else:verify()