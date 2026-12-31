"""Unseen confirmation set and longitudinal reuse of the preceding broad test."""
from plan import read,save,sha
from pathlib import Path
from report import interval
import numpy as np,json,sys
def prepare():
    for g in ['confirm','repeat86']:
        ps=read(g if g=='confirm' else '../relay86/holdout')
        h={}
        for m in ['placed','cutwork']+(['reference'] if g=='confirm' else []):
            if m=='reference':
                rows={f'{i//2:02d}-{i%2}':json.loads(l) for i,l in enumerate(Path('extra/reference.jsonl').read_text().splitlines())}
            else:rows=read(g+'_'+m)
            assert len(rows)==len(ps)*2
            h[m]={}
            for k,r in rows.items():
                i,j=map(int,k.split('-'))
                assert r['seed']==ps[i]['seeds'][j]
                if m!='reference':assert r['text']==ps[i]['text']
                else:assert r['index']==i
                b=Path(g,m,k+'.png').read_bytes()
                assert b[16:24]==(1024).to_bytes(4,'big')*2 and sha(b)==r['sha']
                h[m][k]=[r['sha'],0]
        save(g+'_hashes',h)
def report():
    result={}
    for g in ['confirm','repeat86']:
        ps=read(g if g=='confirm' else '../relay86/holdout')
        scores=read(g+'_scores')
        h=read(g+'_hashes')
        r=result[g]=dict(n=2*len(ps))
        stats={}
        for m,expected in h.items():
            rows=sorted([v for v in scores if v['method']==m],key=lambda v:v['key'])
            assert len(rows)==2*len(ps)
            assert all(expected[v['key']][0]==v['sha'] for v in rows)
            u=stats[m]=dict(hit=np.array([int(v['rank']==1) for v in rows]),cosine=np.array([v['align'] for v in rows]),
                aesthetic=np.array([v['aesthetic'] for v in rows]),diversity=np.repeat([v['seed_distance'] for v in rows[::2]],2))
            r[m]={k:round(float(v.mean()),6) for k,v in u.items()}
            r[m]['hits']=int(u['hit'].sum())
            r[m]['unique']=len(set(v['sha'] for v in rows))
        for m in stats:
            if m=='cutwork':continue
            r['cutwork_minus_'+m]={k:interval(v-stats[m][k],np.repeat(np.arange(len(ps)),2),True,cut=len(ps)//2) for k,v in stats['cutwork'].items()}
    save('supplement',result)
    print(result)
if __name__=='__main__':dict(prepare=prepare,report=report)[sys.argv[1]]()
