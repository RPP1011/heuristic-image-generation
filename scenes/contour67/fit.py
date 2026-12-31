"""Estimate drawing distinctiveness and local shape neighborhoods from COCO polygons."""
from collections import defaultdict
from pathlib import Path
import cv2 as cv,numpy as np,json,zipfile,random,math
from relief import Library,paths
from mathops import distance,resize
from plan import save

def describe(m,r):
    # Coarse occupancy, signed distance and log aspect. Include the background margin.
    flat=resize(m.astype('f'),14).ravel()
    signed=resize(np.clip(distance(m),-9,9),10).ravel()/9
    return np.r_[flat,signed*.78,4.3*np.clip(math.log(r),-2.6,2.6)].astype('f')

def build():
    bank=Library()
    forbidden={s['image'] for views in bank.db.values() for view in views for s in view['samples'].values()}
    with zipfile.ZipFile('anno.zip') as z:a=json.load(z.open('annotations/instances_train2017.json'))
    names={c['id']:c['name'] for c in a['categories'] if c['name']!='person'}
    sizes={r['id']:(r['width'],r['height']) for r in a['images']}
    groups=defaultdict(list)
    for q in a['annotations']:
        i=q['image_id'];c=q['category_id']
        if c not in names or i in forbidden or q['iscrowd'] or q['area']<500:continue
        x,y,w,h=q['bbox'];W,H=sizes[i]
        if min(w,h)<9 or min(x,y,W-x-w,H-y-h)<1:continue
        groups[c].append(q)
    del a
    rng=random.Random(6701)
    desc=[];ex=[];labels=[];masks=[];slices={};counts={}
    for c,name in sorted(names.items()):
        rows=groups.pop(c)
        rng.shuffle(rows)
        start=len(ex);seen=set()
        for q in rows:
            if len(seen)>=640:break
            if q['image_id'] in seen:continue
            x,y,w,h=q['bbox']
            m=np.zeros((64,64),'uint8')
            for poly in q['segmentation']:
                pts=np.reshape(poly,(-1,2))
                pts=np.rint((pts-[x,y])*[61/w,61/h]+1).astype('i')
                cv.fillPoly(m,[pts],1)
            if m.sum()<105:continue
            ex.append([q['image_id'],q['id'],round(w/h,6)])
            seen.add(q['image_id']);labels.append(c)
            desc.append(describe(m,w/h));masks.append(m)
        slices[c]=slice(start,len(ex));counts[name]=len(ex)-start
        assert len(seen)>=8,name
    print('TRAIN',len(ex),min(counts.values()),flush=True)
    # Compare each drawing with both orientations, retaining one distance per example.
    X=np.stack(desc);Y=X.copy()
    Y[:,:196]=X[:,:196].reshape(-1,14,14)[:,:,::-1].reshape(-1,196)
    Y[:,196:-1]=X[:,196:-1].reshape(-1,10,10)[:,:,::-1].reshape(-1,100)
    z=np.sum(X*X,1)
    keys=[];features=[]
    for c,name in sorted(names.items()):
        for v in bank.db[name]:
            for k,b in v['samples'].items():
                m=resize(paths(bank.get(k)['outline']).astype('f'),64)>.5
                features.append(describe(m,b['ratio']));keys.append((k,c))
    result={};byclass=defaultdict(list);labels=np.array(labels)
    for off in range(0,len(keys),48):
        F=np.array(features[off:off+48])
        norm=np.sum(F*F,1)[:,None]+z
        D=norm-2*(F@X.T);E=norm-2*(F@Y.T)
        for j,(k,c) in enumerate(keys[off:off+48]):
            ds=np.minimum(D[j],E[j])
            n=np.argpartition(ds,64)[:64]
            n=n[np.argsort(ds[n])]
            sl=slices[c];ix=sl.start+np.argsort(ds[sl])[:8]
            # Use both local votes and the distance to the nearest competing categories.
            hits=int(sum(labels[n]==c))
            rival=np.partition(ds[labels!=c],7)[:8].mean()
            gap=math.log((1+float(rival))/(1+float(ds[ix].mean())))
            raw=math.log1p(hits)+1.6*gap
            byclass[c].append((k,raw))
            result[k]=dict(kind=names[c],votes=hits,gap=round(gap,5),
                neighbors=[[int(i),int(E[j,i]<D[j,i])] for i in ix])
    for c,rows in byclass.items():
        values=[v for _,v in rows]
        for k,v in rows:result[k]['score']=round(float(np.clip((v-np.mean(values))/max(.65,np.std(values)),-2,2)),5)
    keep=sorted({i for b in result.values() for i,_ in b['neighbors']})
    index={v:j for j,v in enumerate(keep)}
    for b in result.values():b['neighbors']=[[index[i],m] for i,m in b['neighbors']]
    with zipfile.ZipFile('prior.zip','w') as out:
        data=dict(examples=[ex[i] for i in keep],drawings=result)
        for name,buf in [('index.json',json.dumps(data,sort_keys=True,separators=(',',':')).encode()),('occupancy.bin',np.packbits(np.stack([masks[i] for i in keep])).tobytes())]:
            out.writestr(zipfile.ZipInfo(name),buf,compress_type=zipfile.ZIP_DEFLATED)
    save('fit_stats',dict(categories=counts,examples=len(ex),retained=len(keep),queries=len(result),excluded=len(forbidden)))
    print('TRAINED',len(result),len(keep),flush=True)
if __name__=='__main__':build()
