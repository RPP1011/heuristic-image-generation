"""Paired 2 x 2 x 2 follow-up on the same 96 prompts. Keep entire prompt clusters together."""
from report import interval,read
import numpy as np
from pathlib import Path
import json

# tuple is (borrow brightness, borrow chroma, deform)
STYLES={(0,0,0):'self',(0,1,0):'chroma',(1,0,0):'luma',(1,1,0):'palette',
        (0,0,1):'bend',(0,1,1):'chroma_bend',(1,0,1):'luma_bend',(1,1,1):'clarity'}

def effect(vals,g):
    out={}
    for i,name in enumerate(['brightness','chroma','shape']):
        d=np.mean([vals[key] if key[i] else -vals[key] for key in STYLES],axis=0)*2
        out[name]=interval(d,g,True)
    return out

def main():
    hashes={**read('hashes'),**read('more_hashes')}
    scores=read('scores')+read('more_scores')
    det={**read('presence'),**read('more_presence')}
    assert len(scores)==1728 and len(det)==756
    keys=sorted(hashes['anchor'])
    assert len(keys)==192
    active=np.array([hashes['clarity'][k][1]>0 for k in keys])
    assert sum(active)==86 and (active[::2]==active[1::2]).all()
    groups=np.repeat(np.arange(96),2)[active]
    tests=[(k[7:],name) for k,v in sorted(det.items()) if k.startswith('anchor/') for name in v]
    assert len(tests)==118
    g=np.array([int(k[:2]) for k,_ in tests])
    a={};b={};out=dict(overall={},effects={})
    for key,m in [*STYLES.items(),(None,'anchor')]:
        rows=sorted([r for r in scores if r['method']==m],key=lambda r:r['key'])
        assert [r['key'] for r in rows]==keys
        if m!='anchor':
            assert [hashes[m][k][1] for k in keys]==[hashes['clarity'][k][1] for k in keys]
            assert all(hashes[m][k][0]==hashes['anchor'][k][0] for k in keys if not hashes[m][k][1])
        vals=np.array([[r['rank']==1,r['align'],r['aesthetic']] for r in rows])
        a[key]=vals[active]
        obj=np.array([det[m+'/'+k][n] for k,n in tests])
        b[key]=(obj>=.5).astype(float)
        sets=[list(v.values()) for k,v in det.items() if k.startswith(m+'/') and len(v)>1]
        assert len(sets)==30
        out['overall'][m]=dict(hits=int(vals[:,0].sum()),affected_hits=int(a[key][:,0].sum()),
                align=round(float(vals[:,1].mean()),6),aesthetic=round(float(vals[:,2].mean()),5),
                detected=int(b[key].sum()),multi=sum(min(row)>=.5 for row in sets),
                unique=len(set(x[0] for x in hashes[m].values())))
        print(m,*out['overall'][m].values())
    for j,k in enumerate(['hits','align','aesthetic']):
        out['effects'][k]=effect({m:v[:,j] for m,v in a.items()},groups)
    out['effects']['detected']=effect(b,g)
    out['self_minus_anchor_detection']=interval(b[(0,0,0)]-b[None],g)
    out['clarity_minus_anchor_detection']=interval(b[(1,1,1)]-b[None],g)
    for k,v in out['effects'].items():print(k,v)
    print('self and clarity minus anchor',out['self_minus_anchor_detection'],out['clarity_minus_anchor_detection'])
    Path('factor.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
