"""Fit nearest-neighbor part maps from silhouettes, then select disjoint RGB donors."""
from paco_data import load
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,hashlib,math
import numpy as np,cv2
from pycocotools.mask import decode
sys.path[:0]=['../forms','..']
from fit import descriptor, distance, raster, download, ROOT, basis, field
from credits import credit
cv2.setNumThreads(1)
def dump(k,data):Path(k+'.json').write_text(json.dumps(data,separators=(',',':'))+'\n')

def maps(r,n,labels,flip=False):
    z=np.zeros((n,n),np.uint8)
    x,y,w,h=r['bbox']
    u,v=np.meshgrid((np.arange(n,dtype='f')/(n-1)-.08)/.84,(np.arange(n,dtype='f')/(n-1)-.08)/.84)
    a,b=(x+w*u).astype('f'),(y+h*v).astype('f')
    for p in sorted(r['parts'],key=lambda p:-p['area']):
        reg=decode(p['segmentation'])
        z[cv2.remap(reg,a,b,cv2.INTER_NEAREST)>0]=labels.index(p['part'])+1
    z[raster(r,n)==0]=0
    return z[:,::-1].copy() if flip else z

def rank(M,D,rows,r):
    m,d=descriptor([r])
    err,flip=distance(M,D,m[0],d[0])
    err+=np.array([.034*s['touch']+.012*min(3,len(s['segmentation'])-1) for s in rows])
    err[[i for i,s in enumerate(rows) if r['image_id']==s['image_id']]]=100
    return err,flip

def pick(rows,M,D):
    # Density under the mask distance, with a soft penalty for repeated views.
    candidates=[i for i,r in enumerate(rows) if not r['touch'] and r['area']>3000 and len(r['segmentation'])<5]
    if len(candidates)<8:candidates=list(range(len(rows)))
    rng=np.random.default_rng(298)
    ids=rng.choice(candidates,min(80,len(candidates)),replace=False)
    scores={}
    for i in ids:
        r=rows[i]
        err,_=distance(M,D,M[i],D[i])
        scores[i]=np.partition(err,12)[12]+.035*(len(r['segmentation'])-1)-.021*math.log(r['area'])-.014*min(6,len({p['part'] for p in r['parts']}))
    selected=[]
    for _ in range(3):
        i=min(scores,key=scores.get)
        selected.append(i)
        err,_=distance(M,D,M[i],D[i])
        scores={j:v+.18*math.exp(-err[j]/.083) for j,v in scores.items() if rows[i]['image_id']!=rows[j]['image_id']}
    return selected

def eligible(groups):
    return {k:[r for r in rows if len({p['part'] for p in r['parts']})>=2] for k,rows in groups.items() if k!='sports ball'}

def main():
    groups=eligible(load())
    anchors={};exclude=set()
    for k,rows in sorted(groups.items()):
        M,D=descriptor(rows)
        anchors[k]=pick(rows,M,D)
        exclude.update(rows[j]['image_id'] for j in anchors[k])
    # Prevent any selected target RGB from entering the earlier fallback, too.
    old={r['image_id'] for r in json.loads(Path('credits.json').read_text()).values()}
    for k,rows in sorted(groups.items()):
        if not any(rows[j]['image_id'] in old for j in anchors[k]):continue
        ids=[j for j,r in enumerate(rows) if r['image_id'] not in old]
        sub=[rows[j] for j in ids]
        anchors[k]=[ids[j] for j in pick(sub,*descriptor(sub))]
        exclude.update(rows[j]['image_id'] for j in anchors[k])
    candidates={}
    for k,rows in sorted(groups.items()):
        M,D=descriptor(rows)
        for j in anchors[k]:
            e,f=rank(M,D,rows,rows[j])
            used=set(exclude);sel=[]
            for i in np.argsort(e):
                r=rows[i]
                if r['image_id'] in used or r['im']['license'] not in (4,5):continue
                used.add(r['image_id'])
                sel.append(dict(index=int(i),flip=bool(f[i]),err=float(e[i])))
                if len(sel)==10:break
            candidates[rows[j]['id']]=sel
    def choose(pair):
        name,j=pair;rows=groups[name]
        selected=[]
        for q in candidates[rows[j]['id']]:
            r=rows[q['index']]
            if download(r):selected.append(q)
            if len(selected)==4:break
        print(name,j,len(selected),flush=True)
        assert len(selected)==4
        return dict(name=name,index=int(j),donors=selected)
    with ThreadPoolExecutor(10) as pool:
        scenes=list(pool.map(choose,[(k,j) for k in anchors for j in anchors[k]]))
    dump('selection',scenes)
    refs={}
    for s in scenes:
        for q in s['donors']:
            r=groups[s['name']][q['index']];im=r['im']
            key='paco'+str(r['id'])
            refs[key]=dict(image=im['file_name'],source=im['flickr_url'],license=im['license'],image_id=im['id'],
                           sha256=hashlib.sha256((ROOT/im['file_name']).read_bytes()).hexdigest())
    with ThreadPoolExecutor(6) as pool:refs=dict(pool.map(credit,refs.items()))
    dump('source_info',refs)
    print('ready',len(refs),sum('author' in r for r in refs.values()))
if __name__=='__main__':main()
