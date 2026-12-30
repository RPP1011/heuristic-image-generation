"""Reproduce paired estimates from archived image-level scores without a GPU."""
import io,json,tarfile
from pathlib import Path
import numpy as np

def read(f):return json.loads(Path(f+'.json').read_text())
def interval(values,groups,stratify=False):
    # Draw prompt clusters with replacement. Keep both seeds and all their categories together.
    rng=np.random.default_rng(202651)
    s=np.bincount(groups,weights=values,minlength=96)
    n=np.bincount(groups,minlength=96)
    g=np.flatnonzero(n)
    pools=[g[g<48],g[g>=48]] if stratify else [g]
    ix=np.concatenate([rng.choice(p,(10000,len(p))) for p in pools if len(p)],axis=1)
    b=s[ix].sum(1)/n[ix].sum(1)
    return np.round([np.mean(values),*np.percentile(b,[2.5,97.5])],6).tolist()
def metrics():
    with tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in sorted(Path('../anchor/archive').glob('*.chunk'))))) as ar:
        old=json.load(ar.extractfile('scores.json'))
        digest={k:h for h,k in (line.decode().split() for line in ar.extractfile('hashes.txt'))}
    hashes=read('hashes')
    data=read('scores')
    assert len(data)==768
    variants=['anchor','self','palette','clarity']
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    for k in keys:
        h=hashes['anchor'][k][0]
        assert h==digest['anchor/'+k+'.png']
        for m in variants:
            if hashes[m][k][1]==0:assert hashes[m][k][0]==h
    def extract(rows,m):
        a=sorted([r for r in rows if r['method']==m],key=lambda r:r['key'])
        assert [r['key'] for r in a]==keys
        return np.array([[r['rank']==1,r['align'],r['aesthetic'],a[i-i%2]['seed_distance']] for i,r in enumerate(a)])
    tables={m:extract(data,m) for m in variants}
    tables['reference']=extract(old,'reference')
    y=tables['anchor']-extract(old,'anchor')
    result={'anchor_replay_max_delta':np.max(abs(y),0).tolist(),'captions':{},'detection':{},'isolation':{}}
    print('Anchor replay score differences',result['anchor_replay_max_delta'])
    active=np.array([hashes['clarity'][k][1]>0 for k in keys])
    print('Affected',active.sum(),'of 192 images')
    for tag,keep in [('all',np.ones(len(keys),bool)),('affected',active)]:
        block=result['captions'][tag]={}
        groups=np.repeat(np.arange(96),2)[keep]
        for m,a in tables.items():
            x=a[keep]
            block[m]=dict(n=len(x),hits=int(x[:,0].sum()),parti=int(x[groups<48,0].sum()),coco=int(x[groups>=48,0].sum()),
                          align=float(x[:,1].mean()),aesthetic=float(x[:,2].mean()),diversity=float(x[:,3].mean()))
            print(tag,m,block[m]['hits'],block[m]['parti'],block[m]['coco'],x.mean(0).round(5))
        for m,base in [('clarity','anchor'),('self','anchor'),('palette','self'),('clarity','palette'),('clarity','reference')]:
            delta=(tables[m]-tables[base])[keep]
            block[m+'_minus_'+base]={k:interval(d,groups,True) for k,d in zip(['hit','align','aesthetic','diversity'],delta.T)}
        print('clarity minus anchor',block['clarity_minus_anchor'])
    det=read('presence')
    olddet=read('../anchor/presence')
    for k,v in olddet.items():
        if k.startswith('reference/'):det[k[:-4]]=v
    target=read('../anchor/targets')
    assert len(det)==420
    assert all(set(det[m+'/'+i+'-'+str(j)])==set(t['wanted'].values()) for i,t in target.items() for j in (0,1) for m in tables)
    result['anchor_detection_disagreements']=sum((v>=.5)!=(olddet[k+'.png'][label]>=.5) for k,a in det.items() if k.startswith('anchor/') for label,v in a.items())
    print('Anchor detection disagreements',result['anchor_detection_disagreements'])
    for threshold in [.3,.5,.7]:
        out=result['detection'][str(threshold)]={}
        for m in tables:
            z=[np.array(list(v.values()))>=threshold for k,v in det.items() if k.startswith(m+'/')]
            r=out[m]=[int(np.concatenate(z).sum()),sum(int(t.all()) for t in z),sum(int(t.all()) for t in z if len(t)>1)]
            if threshold==.5:print('class, complete, multi',m,r)
    layers=read('layers')
    single=read('isolated')
    assert len(single)==1272
    ids=sorted(layers['anchor'])
    assert len(ids)==106 and ids==sorted(layers['clarity'])
    views=['scene','solo','bare','plain','one','center','large']
    def matrix(m):
        out=[]
        for k in ids:
            name=layers[m][k]['name']
            out.append([det[m+'/'+k[:4]][name]]+[single[m+'/'+k+'-'+v][name] for v in views[1:]])
        return np.array(out)
    print('Detected',views)
    scores={m:matrix(m) for m in layers}
    typ=np.array([layers['anchor'][k]['kind'] for k in ids])
    print('Kinds',np.unique(typ,return_counts=True))
    for name,sel in [('all',typ!=''),('photo',typ=='photo'),('actor',typ=='actor'),('other',~np.isin(typ,['actor','photo']))]:
        if not sel.any():continue
        g=np.array([int(i[:2]) for i in ids])[sel]
        r=result['isolation'][name]=dict(n=int(sel.sum()),prompts=len(set(g)),views=views)
        for m,a in scores.items():
            x=a[sel]
            r[m]={str(t):(x>=t).sum(0).tolist() for t in [.3,.5,.7]}
            r[m]['means']=x.mean(0).round(5).tolist()
            print(name,m,len(x),r[m]['0.5'],r[m]['means'])
            r[m]['transitions']={}
            for i in range(1,len(views)):
                d=(x[:,i]>=.5).astype(float)-(x[:,i-1]>=.5)
                r[m]['transitions'][views[i]]=dict(change=interval(d,g),gain=int((d>0).sum()),loss=int((d<0).sum()))
        r['clarity_minus_anchor']={}
        for i,v in enumerate(views):
            d=(scores['clarity'][sel,i]>=.5).astype(float)-(scores['anchor'][sel,i]>=.5)
            r['clarity_minus_anchor'][v]=interval(d,g)
    return result
if __name__=='__main__':
    r=metrics()
    Path('report.json').write_text(json.dumps(r,indent=2)+'\n')
