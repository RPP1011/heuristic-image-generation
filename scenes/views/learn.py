"""Learn three typical and three contrasting view neighborhoods per class."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json,base64,hashlib
import cv2
import numpy as np
sys.path[:0]=['../forms','../quilt','..']
from fit import read,raster,download,ROOT,basis,descriptor,distance,field
from credits import credit
from register import align,dump

cv2.setNumThreads(1)
def features(rows):
    m=np.stack([raster(r,24) for r in rows]).astype('f')
    return m,np.log(np.array([r['bbox'][2]/r['bbox'][3] for r in rows],'f'))

def learn(data):
    # Different image-license groups split the reference set from render candidates.
    rng=np.random.default_rng(3833)
    names=sorted(data)
    gallery,ids=[],{}
    for name in names:
        pool=sorted([r for r in data[name] if r['im']['license'] not in (4,5)],key=lambda r:r['id'])
        rng.shuffle(pool)
        pool.sort(key=lambda r:r['touch'])
        ix=rng.choice(min(120,len(pool)),120,replace=len(pool)<120)
        examples=[pool[j] for j in ix]
        ids[name]=[r['id'] for r in examples]
        gallery.extend(examples)
    g,ratio=features(gallery)
    flat=g.reshape(len(g),-1)
    mirror=g[:,:,::-1].reshape(len(g),-1).copy()
    mass=flat.sum(1)
    plans={}
    for k,name in enumerate(names):
        pool=[r for r in data[name] if r['im']['license'] in (4,5)]
        rows=sorted(pool,key=lambda r:(r['touch'],-r['area'],r['id']))[:240]
        m,d=features(rows)
        x=m.reshape(len(rows),-1)
        same=np.maximum(x@flat.T,x@mirror.T)
        cost=(x.sum(1)[:,None]+mass-2*same)/576+.105*np.abs(d[:,None]-ratio)
        cost=cost.reshape(len(rows),len(names),120)
        # Average distance to the closest four masks of each class.
        means=np.partition(cost,3,axis=2)[:,:,:4].mean(2)
        within=means[:,k].copy()
        means[:,k]=np.inf
        rival=means.argmin(1)
        other=means.min(1)
        penalty=np.array([.35*r['touch']+.024*min(3,len(r['segmentation'])-1)+
                          .048*min(2,4500/r['area']) for r in rows])
        common=within+penalty
        ranked=common+.16*np.log((within+.025)/(other+.025))
        plans[name]={}
        for method,scores in [('typical',common),('contrast',ranked)]:
            costs=scores.copy()
            ordered=[]
            for _ in range(8):
                i=int(costs.argmin())
                if not np.isfinite(costs[i]):break
                r=rows[i]
                ordered.append(dict(id=r['id'],within=round(float(within[i]),6),
                           competitor=names[int(rival[i])],outside=round(float(other[i]),6),
                           quality_penalty=round(float(penalty[i]),6),score=round(float(scores[i]),6)))
                # Discourage redundant views. Do not choose one photograph twice per class.
                diff,_=distance(m,d,m[i],d[i])
                costs+=.11*np.exp(-diff/.065)
                for j,t in enumerate(rows):
                    if t['image_id']==r['image_id']:costs[j]=np.inf
            assert len(ordered)>=3,name
            plans[name][method]=ordered
    dump('ranking.json',dict(references=ids,plans=plans))
    return plans

def group(train,plans):
    tasks={}
    for name,p in plans.items():
        rows=[r for r in train[name] if r['im']['license'] in (4,5)]
        idx={r['id']:i for i,r in enumerate(rows)}
        m,d=descriptor(rows)
        penalty=np.array([.14*r['touch']+.028*min(3,len(r['segmentation'])-1)+
                          .05*min(2,4000/r['area']) for r in rows])
        for seq in p.values():
            for rec in seq[:4]:
                key=rec['id']
                if key in tasks:continue
                j=idx[key]
                err,flip=distance(m,d,m[j],d[j])
                seen=set()
                donors=[]
                for i in [j,*np.argsort(err+penalty)]:
                    r=rows[i]
                    if r['image_id'] in seen:continue
                    donors.append((r,bool(flip[i])))
                    seen.add(r['image_id'])
                    if len(donors)==7:break
                tasks[key]=donors
    return tasks

def prototype(donors):
    def sdf(a):
        return cv2.distanceTransform(a,cv2.DIST_L2,5)-cv2.distanceTransform(1-a,cv2.DIST_L2,5)
    masks=[raster(r,256)[:,::-1].copy() if flip else raster(r,256) for r,flip in donors]
    fields=np.stack([np.clip(sdf(m),-9,9) for m in masks])
    # Truncate the distance field to avoid erasing thin structures at large disagreements.
    f=np.average(fields,axis=0,weights=[.45,.32,.23])
    target=(f>0).astype(np.uint8)
    if target.sum()<100:raise ValueError('Empty consensus')
    overlap=[round(float((target&m).sum()/(target|m).sum()),5) for m in masks]
    alpha=cv2.GaussianBlur(target*255,(3,3),.73)
    rgba=np.zeros((256,256,4),dtype='uint8')
    rgba[:,:,3]=alpha
    png=cv2.imencode('.png',rgba,[cv2.IMWRITE_PNG_COMPRESSION,9])[1]
    return cv2.resize(target,(192,192),interpolation=cv2.INTER_NEAREST),base64.b64encode(png).decode(),overlap

def main():
    data=read('train')
    if Path('ranking.json').exists():
        plans=json.loads(Path('ranking.json').read_text())['plans']
    else:plans=learn(data)
    tasks=group(data,plans)
    print('proposals',len(tasks),flush=True)
    fetch={r['image_id']:r for p in tasks.values() for r,_ in p[:3]}
    with ThreadPoolExecutor(12) as pool:
        results=list(pool.map(download,fetch.values()))
    print('fetched',sum(results),len(fetch),flush=True)
    catalog,bank,materials,refs={},{},{},{}
    for name,plan in sorted(plans.items()):
        rows=data[name]
        m,d=descriptor(rows)
        index={r['id']:j for j,r in enumerate(rows)}
        catalog[name]={}
        for method,seq in plan.items():
            choices=[]
            for rec in seq[:4]:
                h=rec['id']
                key='obj'+str(h)
                if key not in bank:
                    available=[]
                    for r,flip in tasks[h]:
                        if download(r):available.append((r,flip))
                        if len(available)==3:break
                    if len(available)<3 or available[0][0]['id']!=h:continue
                    target,alpha,overlap=prototype(available)
                    tiles=[];matches=[]
                    for i,(r,flip) in enumerate(available):
                        tile,a,b=align(rows[index[h]],r,flip,target=target)
                        tiles.append(tile)
                        source='obj'+str(r['id'])
                        im=r['im']
                        path=ROOT/im['file_name']
                        refs[source]=dict(image=im['file_name'],source=im['flickr_url'],image_id=im['id'],
                            license=im['license'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        matches.append(dict(source=source,flip=flip,before=a,after=b,iou=overlap[i]))
                    strip=cv2.imencode('.webp',np.concatenate(tiles,1),[cv2.IMWRITE_WEBP_QUALITY,82])[1]
                    materials[key]=dict(strip=base64.b64encode(strip).decode(),matches=matches)
                    ratio=np.exp(np.average([d[index[r['id']]] for r,_ in available],weights=[.45,.32,.23]))
                    bank[key]=dict(id=key,ratio=round(float(ratio),5),alpha=alpha,**basis(rows,index[h],m,d))
                choices.append(dict(**rec,key=key))
                if len(choices)==3:break
            assert len(choices)==3,(name,method)
            catalog[name][method]=choices
        print(name,len(bank),flush=True)
    dump('views.json',dict(catalog=catalog,bank=bank,materials=materials))
    dump('credits.json',refs)
    with ThreadPoolExecutor(7) as pool:
        refs=dict(pool.map(credit,refs.items()))
    dump('credits.json',refs)
    print('ready',len(refs),sum('author' in v for v in refs.values()),flush=True)
if __name__=='__main__':main()
