"""Find three foreign training photos per outline, then register by masks only."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path[:0]=['../forms','..']
from fit import read, descriptor, distance, download, ROOT, raster, field
from credits import credit

cv2.setNumThreads(1)
N=192

def dump(path,x):
    Path(path).write_text(json.dumps(x,separators=(',',':'))+'\n')

def select(train,bank,excluded):
    choices={}
    for name,views in sorted(bank.items()):
        rows=train[name]
        # Exclude every anchor photograph, including those from other categories.
        candidates=[r for r in rows if r['im']['license'] in (4,5) and r['image_id'] not in excluded]
        idx={r['id']:r for r in rows}
        m,d=descriptor(candidates)
        for view in views:
            origin=idx[int(view['id'][3:])]
            M,D=descriptor([origin])
            err,flip=distance(m,d,M[0],D[0])
            penalty=np.array([.09*r['touch']+.05*min(3,len(r['segmentation'])-1)
                            +.06*min(2,5000/r['area']) for r in candidates])
            unique=set()
            picks=[]
            for j in np.argsort(err+penalty):
                r=candidates[j]
                if r['image_id'] in unique:continue
                unique.add(r['image_id'])
                picks.append(dict(id=r['id'],flip=bool(flip[j]),cost=round(float(err[j]+penalty[j]),6)))
                if len(picks)==8:break
            choices[view['id']]=picks
    return choices

def align(origin,source,flip,target=None):
    """Dense inverse motion between signed distance fields. Extend missing pixels by nearest fill."""
    if target is None:target=raster(origin,N)
    m=raster(source,N)
    x,y,w,h=source['bbox']
    grid=np.indices((N,N),dtype='f')[::-1].transpose(1,2,0).copy()
    uv=(grid/(N-1)-.08)/.84
    xy=(uv*[w,h]+[x,y]).astype('f')
    rgb=cv2.remap(cv2.imread(str(ROOT/source['im']['file_name'])),xy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    if flip:
        m=m[:,::-1].copy()
        rgb=rgb[:,::-1].copy()
    flow=cv2.calcOpticalFlowFarneback(field(target),field(m),None,.5,4,31,5,7,1.5,0)
    xy=grid+flow
    core=cv2.erode(m,np.ones((3,3),'uint8'))
    if core.sum()<100:core=m
    _,ids=cv2.distanceTransformWithLabels(1-core,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((ids.max()+1,3),np.uint8)
    lut[ids[core>0]]=rgb[core>0]
    tile=cv2.remap(lut[ids],xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    moved=cv2.remap(m,xy,None,cv2.INTER_NEAREST)
    def iou(a):return round(float((target&a).sum()/(target|a).sum()),5)
    tile[cv2.dilate(target,np.ones((7,7),'uint8'))==0]=128
    return tile,iou(m),iou(moved)

def main():
    train=read('train')
    bank=json.loads(Path('shapes.json').read_text())
    refs=json.loads(Path('sources.json').read_text())
    excluded={r['image_id'] for r in refs.values()}
    rows={r['id']:r for group in train.values() for r in group}
    choices=select(train,bank,excluded)
    print(len(choices),'outlines',flush=True)
    tasks={rows[c['id']]['image_id']:rows[c['id']] for p in choices.values() for c in p[:3]}
    with ThreadPoolExecutor(12) as pool:
        ok=list(pool.map(download,tasks.values()))
    print(sum(ok),'of',len(ok),'downloaded',flush=True)
    all_refs,extra={},{}
    for name,views in sorted(bank.items()):
        for v in views:
            key=v['id']
            data=[]
            tiles=[]
            for c in choices[key]:
                r=rows[c['id']]
                if not download(r):continue
                im=r['im']
                assert im['id'] not in excluded
                f=ROOT/im['file_name']
                tag='obj'+str(r['id'])
                all_refs[tag]=dict(image=im['file_name'],image_id=im['id'],source=im['flickr_url'],
                                   license=im['license'],sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                tile,i,j=align(rows[int(key[3:])],r,c['flip'])
                tiles.append(tile)
                data.append(dict(**c,before=i,after=j,source=tag))
                if len(data)==3:break
            assert len(data)==3,key
            strip=np.concatenate(tiles,1)
            b=cv2.imencode('.webp',strip,[cv2.IMWRITE_WEBP_QUALITY,82])[1]
            extra[key]=dict(matches=data,strip=base64.b64encode(b).decode())
        print(name,flush=True)
    dump('registered.json',extra)
    dump('neighbors.json',{k:v['matches'] for k,v in extra.items()})
    dump('foreign.json',all_refs)
    with ThreadPoolExecutor(6) as pool:
        all_refs=dict(pool.map(credit,all_refs.items()))
    dump('foreign.json',all_refs)
    print('ready',len(all_refs),sum('author' in v for v in all_refs.values()),flush=True)
if __name__=='__main__':main()
