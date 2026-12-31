"""Does a pose chosen solely from a caption resemble the actual held-out pose?"""
from pathlib import Path
import json,re,sys,zipfile
import numpy as np
from plan import save,read
from motion import verbs,pose
from learn import descriptors
from context import Context
from copy import deepcopy

def cases():
    skip={r['image'] for g in ['natural','holdout'] for r in read(g) if 'image' in r}
    with zipfile.ZipFile('anno.zip') as z:
        people={}
        for a in json.load(z.open('annotations/person_keypoints_val2017.json'))['annotations']:
            if a['iscrowd'] or a['area']<2700 or a['image_id'] in skip:continue
            people.setdefault(a['image_id'],[]).append(a)
        captions=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda c:c['id'])
    seen=set()
    for c in captions:
        i=c['image_id']
        if i in seen or len(people.get(i,[]))!=1:continue
        t=c['caption']
        if not re.search(r'\b(person|man|woman|boy|girl|child|guy|lady|player|surfer|skier|skateboarder|rider)\b',t,re.I):continue
        actions=verbs(t)
        if not actions:continue
        a=people[i][0];k=np.array(a['keypoints']).reshape(17,3)[[0,*range(5,17)]]
        if min(k[:,2])<1 or (k[:,2]==2).sum()<10:continue
        xy=k[:,:2].astype(float)
        if np.linalg.norm(xy[1:3].mean(0)-xy[7:9].mean(0))<.13*np.ptp(xy,axis=0).max():continue
        seen.add(i)
        yield i,c['id'],t,actions,xy

def norm(x):
    x=np.asarray(x,dtype=float)
    z=x-x[7:9].mean(0)
    return z/max(np.linalg.norm(z[1:3].mean(0)),1.)
def errors(x,y):
    swap=[0,2,1,4,3,6,5,8,7,10,9,12,11]
    opts=np.array([v*s for v in (x,x[swap]) for s in ([1,1],[-1,1])])
    d=np.linalg.norm(opts-y,axis=2)
    a=d[d.mean(1).argmin()]
    return dict(distance=round(float(a.mean()),6),near=round(float((a<=.5).mean()),6),
        knee=round(float(abs(descriptors(x)[1]-descriptors(y)[1])),6))
def run():
    e=Context()
    rows=[]
    for i,c,t,actions,truth in cases():
        row=dict(image=i,caption=c,actions=actions,values={})
        rows.append(row)
        p=e.plan(t,8147+i)
        actors=[l for l in p['layers'] if 'figure' in l]
        if len(actors)!=1:continue
        for m in ('atelier','scramble','pose'):
            q=deepcopy(p);q['changes81']={}
            if m!='atelier':pose(q,m=='scramble')
            r=next(l['figure'] for l in q['layers'] if 'figure' in l)
            assert i not in r['images']
            row['values'][m]=errors(norm(r['xy']),norm(truth))
        if len(rows)%50==0:print(len(rows),flush=True)
    save('transfer_rows',rows)
def report():
    rows=read('transfer_rows');out={}
    rng=np.random.default_rng(8129)
    for name in ('all','posture','other'):
        sub=[r for r in rows if name=='all' or bool({'sitting','standing'}&set(r['actions']))==(name=='posture')]
        valid=[r['values'] for r in sub if r['values']]
        n=len(valid)
        v=out[name]=dict(eligible=len(sub),measured=n)
        if not n:continue
        ix=rng.integers(n,size=(10000,n))
        for f in ('distance','near','knee'):
            a={m:np.array([r[m][f] for r in valid]) for m in ('atelier','scramble','pose')}
            v[f]={m:round(float(x.mean()),6) for m,x in a.items()}
            for m in ('atelier','scramble'):
                delta=a['pose']-a[m]
                v[f]['pose_minus_'+m]=np.round([delta.mean(),*np.percentile(delta[ix].mean(1),[2.5,97.5])],6).tolist()
        print(name,len(sub),n,v['distance'])
    save('transfer',out)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
