"""Diagnostic with oracle object identities. No generation or parameter selection."""
import numpy as np,json,zipfile,sys,itertools
from collections import defaultdict
from pathlib import Path
from tableau import library

def relative(x):
    return np.array([[(u[0]-v[0])/max(u[2],v[2]),(u[1]-v[1])/max(u[2],v[2]),np.log(u[2]/v[2])] for u,v in itertools.combinations(x,2)])

def residual(x,y):
    return min((np.abs(x-y*[s,1,1]) for s in [1,-1]),key=lambda err:err.sum())

def estimate(rows,truth):
    data=[relative(np.array(r['boxes'])[:,:3]) for r in rows]
    def stats(x):
        e=residual(x,truth)
        return [round(float(e.mean()),6),int(np.all(e<=[.35,.35,np.log(2)])),round(float(abs(e[:,2]).mean()),6)]
    # Use one global left/right reflection per scene. A medoid keeps all triples feasible.
    a=data[:7]
    medoid=min(range(len(a)),key=lambda j:sum(residual(a[j],q).sum() for q in a))
    return dict(first=stats(a[0]),medoid=stats(a[medoid]),source=rows[0]['source'])

def evaluate():
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_val2017.json'))
        cap=json.load(z.open('annotations/captions_val2017.json'))
    captions={}
    for r in sorted(cap['annotations'],key=lambda r:r['id']):
        captions.setdefault(r['image_id'],r)
    area={i['id']:i['width']*i['height'] for i in ann['images']}
    cats={i['id']:i['name'] for i in ann['categories']}
    groups=defaultdict(dict)
    for r in ann['annotations']:
        i=r['image_id']
        if r['iscrowd'] or r['area']<.005*area[i]:continue
        x,y,w,h=r['bbox'];c=cats[r['category_id']]
        groups[i][c]=max(groups[i].get(c,(0,)),(w*h,x+w/2,y+h/2,max(w,h)))
    lib=library()
    other={q['image'] for f in ['natural','holdout'] for q in json.loads(Path(f+'.json').read_text()) if 'image' in q}
    ids=sorted(i for i,g in groups.items() if i not in other and len(g)>=3)
    assert not set(ids)&set(map(int,lib.ids))
    rows=[]
    for j,i in enumerate(ids):
        names=tuple(sorted(sorted(groups[i],key=lambda c:(-groups[i][c][0],c))[:3]))
        truth=relative(np.array([groups[i][c][1:] for c in names]))
        q=captions[i]
        row=dict(image=i,caption_id=q['id'],names=names)
        inputs={'labels':'','caption':q['caption'],'shuffled':captions[ids[(j+1)%len(ids)]]['caption']}
        for m,t in inputs.items():
            found=lib.retrieve(names,t)
            if not found or len(found[0]['mapping'])!=3:break
            row[m]=estimate(found,truth)
        rows.append(row)
    Path('triads_raw.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')

def report():
    rows=json.loads(Path('triads_raw.json').read_text())
    r=[q for q in rows if 'caption' in q and 'shuffled' in q]
    out=dict(total=len(rows),matched=len(r))
    for m in ['labels','caption','shuffled']:
        for k in ['first','medoid']:
            v=np.array([q[m][k] for q in r])
            out[m+'_'+k]=dict(mae=round(float(v[:,0].mean()),6),all_close=int(v[:,1].sum()),log_size=round(float(v[:,2].mean()),6))
    for b in ['labels','shuffled']:
        for k in ['first','medoid']:
            d=np.array([q['caption'][k][0]-q[b][k][0] for q in r])
            rng=np.random.default_rng(781)
            boots=np.array([rng.choice(d,(100,len(d))).mean(1) for _ in range(100)]).ravel()
            out['caption_minus_'+b+'_'+k]=np.round([d.mean(),*np.percentile(boots,[2.5,97.5])],6).tolist()
    Path('triads.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    if '--report' not in sys.argv:evaluate()
    report()
