"""Freeze the first Folio program. Let only the retrieval stage read a new caption."""
from pathlib import Path
import numpy as np,sys,copy
from plan import read,sha,save
restored='--restore' in sys.argv
prefix='restored_' if restored else ''
dest='restored' if restored else 'locked'
def render():
    from relay import apply
    from folio import Folio
    from stream import encode
    e=Folio('folio');ps=read('focus');h=read('focus_hashes')
    if restored:
        from restore import install
        install()
    root=Path(dest,'focus/edit');root.mkdir(parents=True,exist_ok=True)
    rows={}
    for i in range(0,len(ps),2):
        for seed,value in enumerate(ps[i]['seeds']):
            p=e.plan(ps[i]['text'],value)
            for j in [0,1]:
                k=f'{i+j:02d}-{seed}';q=copy.deepcopy(p)
                q['text']=ps[i+j]['text']
                apply(e.lib,q,'relay')
                q['text']=p['text']
                assert q['backdrop']==p['backdrop']
                for a,b in zip(q['layers'],p['layers']):
                    assert all(a.get(t)==b.get(t) for t in ('kind','donors','images','tone','fusion'))
                buf=encode(e.render(q));digest=sha(buf)
                if not j and not restored:assert digest==h['relay'][k][0]
                if restored and not set(ps[i+j]['text'].lower().split())&{'standing','beside','sitting'}:
                    assert digest==read('edits')[k]['sha']
                (root/(k+'.png')).write_bytes(buf)
                rows[k]=dict(sha=digest,seed=value,links=q['links86'],figures=[t['figure']['xy'] for t in q['layers'] if 'figure' in t],
                    layout=[[l['x'],l['y'],l['extent']] for l in q['layers']])
    save(prefix+'edits',rows)
    save(dest+'/focus_hashes',{'edit':{k:[r['sha'],0] for k,r in rows.items()}})
    Path(dest,'focus.json').write_bytes(Path('focus.json').read_bytes())
    print('EDITED',len(rows))

def report():
    from report import interval
    rows=read(prefix+'edits')
    scores={v['key']:v['action_margin'] for v in read(prefix+'edit_scores')}
    data=read(prefix+'edit_contact')
    out={}
    for name,idx in [('all',range(32)),('beside',range(16)),('looking',range(16,32))]:
        values=[]
        for i in idx:
            for s in (0,1):
                a,b=[f'{i*2+j:02d}-{s}' for j in (0,1)]
                x,y=scores[a],scores[b]
                u,v=rows[a],rows[b]
                seen=all('gap' in data['edit/'+k] for k in (a,b))
                differ=u['sha']!=v['sha']
                values.append([differ, x+y>1e-6,abs(x+y)<=1e-6,x>0 and y>0,seen,seen and x>0 and y>0,(x+y)*.5])
        val=np.array(values)
        r=dict(zip(['changed','win','tie','preferred','both','strict'],val[:,:6].sum(0).astype(int).tolist()))
        r['trials']=len(values)
        r['margin']=interval(val[:,6],np.repeat(np.arange(len(idx)),2))
        r['assignment']=interval(val[:,1]+.5*val[:,2],np.repeat(np.arange(len(idx)),2))
        out[name]=r
    save(prefix+'probe',out);print(out)
if __name__=='__main__':dict(render=render,report=report)[sys.argv[1]]()
