"""Fit a shared cuboid grammar against instance silhouettes. No RGB or part annotations."""
from itertools import product
from collections import Counter
import random,math,json,zipfile
from pathlib import Path
import numpy as np
import cv2
from prompts import VOCAB
cv2.setNumThreads(1)

SIZE=32
def sample(rng):
    # The same prior is sampled once for all classes.
    u=lambda a,b:round(rng.uniform(a,b),4)
    choice=rng.choice
    back=choice(['none','none','rail','panel','panel','slats'])
    style=choice(['posts','posts','posts','plinth','panels'])
    return dict(base=style,back=back,arms=back!='none' and rng.random()<.40,
                height=u(.27,.75),thickness=u(.06,.20),width=u(.047,.125),
                gap=u(.00,.09),depth=u(.12,.55),shear=u(-.36,.36),taper=u(.025,.145),
                rise=u(.21,.58),arm=u(.23,.56),count=choice([2,3,4]))
def parts(q):
    # Each instruction is a box in x, z (rear to front), y (down).
    h,t,w,g=[q[n] for n in ['height','thickness','width','gap']]
    out=[]
    def box(part,x,z,y,X,Z,Y):
        assert x<X and z<Z and y<Y
        out.append([part,*[round(a,5) for a in (x,z,y,X,Z,Y)]])
    if q['base']=='posts':
        for z in (g,1-g-w):
            for x in (g,1-g-w):box('post',x,z,h+t,x+w,z+w,1)
    elif q['base']=='panels':
        for x in (g,1-g-w):box('panel',x,g,h+t,x+w,1-g,1)
    else:box('plinth',g,g,h+t,1-g,1-g,1)
    box('deck',0,0,h,1,1,h+t)
    if q['back']=='panel': box('back',0,0,0,1,w,h)
    elif q['back']!='none':
        for x in (0,1-w):box('stile',x,0,0,x+w,w,h)
        n=q['count'] if q['back']=='slats' else 1
        for i in range(n):
            y=h*i/n
            box('rail',w,0,y,1-w,w,y+(h*q['rise']/n))
    if q['arms']:
        for x in (0,1-w):box('arm',x,w,h*q['arm'],x+w,1,h)
    return out

def project(q):
    corners=[]
    for _,x,z,y,X,Z,Y in parts(q):
        corners.append([[a+(1-b)*(q['shear']+q['taper']*(1-2*a)),c+q['depth']*b]
            for a,b,c in product((x,X),(z,Z),(y,Y))])
    p=np.array(corners)
    low=p.min((0,1))
    return (p-low)/(p.max((0,1))-low)
def raster(q):
    mask=np.zeros((SIZE,SIZE),np.uint8)
    for box in np.rint(project(q)*(SIZE-1)).astype('i'):
        cv2.fillConvexPoly(mask,cv2.convexHull(box),1)
    return mask
def read(split,held,metadata=False):
    with zipfile.ZipFile('anno.zip') as z:
        a=json.loads(z.read('annotations/instances_'+split+'2017.json'))
    names={r['id']:r['name'] for r in a['categories']}
    images={r['id']:r for r in a['images']}
    out={n:{} for n in VOCAB}
    for r in a['annotations']:
        name=names[r['category_id']]
        i=r['image_id']
        if name not in out or i in held or r['iscrowd']:continue
        x,y,w,h=r['bbox']
        im=images[i]
        if min(w,h)<42 or min(x,y,im['width']-x-w,im['height']-y-h)<2:continue
        if r['area']<1600 or not .20<r['area']/(w*h)<.97:continue
        if i in out[name] and r['area']<=out[name][i][0]:continue
        m=np.zeros((SIZE,SIZE),np.uint8)
        for component in r['segmentation']:
            pts=(np.array(component).reshape(-1,2)-[x,y])/[w,h]
            cv2.fillPoly(m,[np.rint(pts*(SIZE-1)).astype('i')],1)
        if not m.any():continue
        _,_,s,_=cv2.connectedComponentsWithStats(m)
        if s[1:,4].max()<.85*m.sum():continue
        out[name][i]=(r['area'],m,math.log(w/h))
    for k,v in out.items():
        ids=sorted(v)
        random.Random(1733).shuffle(ids)
        ids=ids[:1800]
        out[k]=np.stack([v[i][1] for i in ids])
        if metadata:out[k]=(out[k],np.array([v[i][2] for i in ids]),ids)
        print(split,k,len(v),len(ids),flush=True)
    return out

def score(data,bank):
    X=data.reshape(len(data),-1).astype('f')
    Y=bank.reshape(len(bank),-1).astype('f')
    inter=X@Y.T
    return inter/(X.sum(1,keepdims=True)+Y.sum(1)-inter)
def fit(masks,bank):
    # Greedy facility location with diminishing returns for near-duplicate hypotheses.
    iou=score(masks,bank)
    affinity=np.round(iou.astype('d')**6,7)
    best=np.zeros(len(iou))
    ids=[]
    for _ in range(8):
        gain=np.maximum(affinity-best[:,None],0).mean(0)
        gain[ids]=-1
        j=int(np.argmax(gain))
        ids.append(j)
        best=np.maximum(best,affinity[:,j])
    wins=np.bincount(iou[:,ids].argmax(1),minlength=len(ids))
    return ids,wins.tolist()
def distinctive(train,bank):
    # Average a sharp similarity kernel within each class to give equal prior mass.
    # Favor shapes with good absolute coverage and few close matches in competing classes.
    density=np.stack([np.mean(score(x,bank).astype('d')**18,axis=0) for x in train.values()])
    out={}
    for key,p in zip(train,density):
        purity=p/(density.sum(0)+1e-8)
        quality=purity*np.minimum(1,p/np.percentile(p,94))**.4
        ids=[]
        for _ in range(8):
            j=int(quality.argmax())
            ids.append(j)
            sim=score(bank[j:j+1],bank)[0]
            quality*=np.maximum(0,1-sim**4)
        out[key]=(ids,purity)
    return out

def main():
    held={r['image'] for r in json.loads(Path('prompts.json').read_text())}
    train=read('train',held)
    valid=read('val',held)
    rng=random.Random(152931)
    library=[sample(rng) for i in range(4096)]
    bank=np.stack([raster(q) for q in library])
    pooled=np.concatenate([v[:min(300,min(map(len,train.values())))] for v in train.values()])
    groups={}
    checks={}
    for key,x in [('pooled',pooled),*train.items()]:
        ids,wins=fit(x,bank)
        programs=[]
        for j,n in zip(ids,wins):
            q=library[j]
            programs.append(dict(index=j,wins=n,parameters=q,blocks=parts(q)))
        groups[key]=programs
        checks[key]=dict(train=len(x),ids=ids,wins=wins)
        print(key,[(r['parameters']['base'],r['parameters']['back'],r['wins']) for r in programs],flush=True)
    for k,(ids,purity) in distinctive(train,bank).items():
        checks[k]['distinct_ids']=ids
        groups['distinct/'+k]=[dict(index=j,purity=round(float(purity[j]),5),parameters=library[j],
                                   blocks=parts(library[j])) for j in ids]
        print('distinct',k,[(library[j]['base'],library[j]['back'],round(float(purity[j]),2)) for j in ids],flush=True)
    for k,v in valid.items():
        row=checks[k]
        row['validation']=len(v)
        for key,ids in [('pooled',checks['pooled']['ids']),('conditional',row['ids']),('distinct',row['distinct_ids'])]:
            ious=score(v,bank[ids])
            row[key]=dict(
                first=float(ious[:,0].mean()),uniform=float(ious.mean()),best_of_8=float(ious.max(1).mean()))
    Path('furniture.json').write_text(json.dumps(groups,separators=(',',':'))+'\n')
    Path('validation.json').write_text(json.dumps(checks,indent=2)+'\n')

if __name__=='__main__':main()
