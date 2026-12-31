"""Evaluate the frozen replication and check variation among the 1024 px outputs."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from report import interval,read
METHODS=['chroma','straight','splice','triple','reference']

def pixels():
    import cv2
    cv2.setNumThreads(1)
    out={}
    for m,items in read('fresh_hashes').items():
        x=[]
        for key,(digest,_) in sorted(items.items()):
            raw=Path('fresh',m,key+'.png').read_bytes()
            assert hashlib.sha256(raw).hexdigest()==digest
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            assert bgr.shape==(1024,1024,3)
            x.append(cv2.resize(bgr,(32,32),interpolation=cv2.INTER_AREA).ravel())
        x=np.array(x,float)/255
        s=(x*x).sum(1)
        dist=np.sqrt(np.maximum(0,s[:,None]+s[None,:]-2*x@x.T)/x.shape[1])
        i=np.arange(len(x))
        pair=dist[i,i^1]
        z=i//2
        dist[z[:,None]==z[None,:]]=np.inf
        nearest=dist.min(1)
        out[m]=dict(within=float(np.median(pair)),other=float(np.median(nearest)),near=int(sum(nearest<.01)))
    Path('fresh_pixels.json').write_text(json.dumps(out,indent=1)+'\n')

def report():
    ps=read('holdout')
    old=read('exclude')
    assert len({p['text'].lower() for p in ps})==96
    for i,p in enumerate(ps):
        assert i==p['index'] and p['text'].lower() not in old['text']
        if i<48:assert p['group']=='parti' and p['row'] not in old['row']
        else:assert p['group']=='coco' and p['image'] not in old['image']
    hashes=read('fresh_hashes')
    data=read('fresh_scores')
    assert len(data)==960
    times=read('fresh_time')
    presence=read('fresh_presence')
    targets=read('fresh_targets')
    assert len(presence)==len(targets)*10
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    groups=np.repeat(np.arange(96),2)
    active=np.array([hashes['chroma'][k][1]>0 for k in keys])
    print('activated',sum(active),'images')
    assert (active[::2]==active[1::2]).all()
    out=dict(active=int(sum(active)),pixels=read('fresh_pixels'))
    metrics={};detection={}
    for m in METHODS:
        rows=sorted([r for r in data if r['method']==m],key=lambda r:r['key'])
        assert [r['key'] for r in rows]==keys==sorted(hashes[m])==sorted(times[m])
        assert all(len({hashes[u][k][0] for u in METHODS[:-1]})==1 for k in keys if not hashes['chroma'][k][1])
        a=metrics[m]=np.array([[r['rank']==1,r['align'],r['aesthetic'],rows[i-i%2]['seed_distance']] for i,r in enumerate(rows)])
        tm=np.array(list(times[m].values()))
        d=[presence[m+'/'+k] for k in keys if k[:2] in targets]
        assert all(set(presence[m+'/'+k])==set(targets[k[:2]]['wanted'].values()) for k in keys if k[:2] in targets)
        g=[int(k[:2]) for k in keys if k[:2] in targets for _ in targets[k[:2]]['wanted']]
        b=detection[m]=np.array([v>=.5 for t in d for v in t.values()],float)
        multi=[v for v in d if len(v)>1]
        z=out[m]=dict(hits=int(a[:,0].sum()),parti=int(a[:96,0].sum()),coco=int(a[96:,0].sum()),
          affected=int(a[active,0].sum()),align=float(a[:,1].mean()),aesthetic=float(a[:,2].mean()),diversity=float(a[:,3].mean()),
          unique=len(set(r[0] for r in hashes[m].values())),ms=np.percentile(tm[:,0],[50,95]).round(2).tolist(),
          rss=int(tm[:,1].max()),cuda=int(tm[:,2].max()),detected=[int(b.sum()),len(b)],
          all_classes=[sum(min(v.values())>=.5 for v in d),len(d)],multi=[sum(min(v.values())>=.5 for v in multi),len(multi)])
        print(m,z)
    for base in ['chroma','straight','triple','reference']:
        delta=metrics['splice']-metrics[base]
        r={k:interval(d,groups,True) for k,d in zip(['hits','align','aesthetic','diversity'],delta.T)}
        r['detected']=interval(detection['splice']-detection[base],g)
        r['affected_hits']=interval(delta[active,0],groups[active],True)
        print('versus',base,r)
        out['splice_minus_'+base]=r
    Path('final.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--pixels' in sys.argv:pixels()
    report()
