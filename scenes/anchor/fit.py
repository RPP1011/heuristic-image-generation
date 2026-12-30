"""Estimate object-to-surface affinities and a bottom-edge prior from COCO panoptic labels."""
from pathlib import Path
from collections import defaultdict,Counter
import base64,zipfile,json,cv2,numpy as np
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ThreadPoolExecutor

N=60
cv2.setNumThreads(1)
def read(split,ids=()):
    prefix='panoptic_'+split+'2017'
    data=json.loads(Path(prefix+'.json').read_text())
    cats={r['id']:r for r in data['categories']}
    rows=sorted(data['annotations'],key=lambda r:r['image_id'])
    if split=='train':rows=[r for i,r in enumerate(rows) if i%8==0 or r['image_id'] in ids]
    with zipfile.ZipFile(prefix+'.zip') as z:
        def decode(row):
            name=prefix+'/'+row['file_name']
            im=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
            h,w=im.shape[:2]
            # Sample at pixel centers before looking up panoptic instance IDs.
            x=im[((np.arange(N)+.5)*h/N).astype(int)][:,((np.arange(N)+.5)*w/N).astype(int)].astype(np.uint32)
            seg=x[:,:,2]+256*x[:,:,1]+65536*x[:,:,0]
            stuff=np.zeros((N,N),np.uint8)
            things=[]
            for r in row['segments_info']:
                cat=cats[r['category_id']]
                if not cat['isthing']:
                    stuff[seg==r['id']]=cat['id']
                elif not r.get('iscrowd') and r['area']>w*h*.0075:
                    a,b,c,d=r['bbox']
                    if d/h<.07 or b+d>=.985*h:continue
                    things.append((cat['name'],(a+c/2)/w,(b+d)/h,c/w,d/h))
            if stuff.any():stuff=stuff[tuple(distance_transform_edt(stuff==0,return_distances=False,return_indices=True))]
            return row['image_id'],stuff,things
        with ThreadPoolExecutor(6) as pool:
            yield cats
            for j,r in enumerate(pool.map(decode,rows)):
                if j%3000==0:print(split,j,flush=True)
                yield r

def below(field,x,y,w):
    cols=np.clip((N*(x+w*np.array([-.25,-.125,0,.125,.25]))).astype(int),0,N-1)
    return field[min(N-1,int(N*y)+1),cols]

def train():
    sources=json.loads(Path('../habitat/sources.json').read_text())
    ids={x['image'] for v in sources.values() for x in v}
    maps={};counts=defaultdict(Counter);locations=defaultdict(list)
    reader=read('train',ids)
    cats=next(reader)
    names={k:v['name'] for k,v in cats.items() if not v['isthing']}
    for i,field,objects in reader:
        if i in ids:
            maps[i]=base64.b64encode(field.tobytes()).decode()
            continue
        if not field.any():continue
        for name,x,y,w,h in objects:
            surface=below(field,x,y,w).tolist()
            for k in ('*',name):
                counts[k].update(surface)
                locations[k].append(y)
    assert set(maps)==ids
    # Smoothed conditional frequencies. Each anchor contributes five observations.
    model={}
    for name,s in counts.items():
        dist={j:round((s[j]+80*counts['*'][j]/sum(counts['*'].values()))/(sum(s.values())+80),6) for j in names}
        med=float(np.median(locations[name]))
        spread=float(np.median(np.abs(np.array(locations[name])-med)))*1.4826
        model[name]=dict(p=dist,n=len(locations[name]),y=round(med,5),sd=round(max(.12,spread),5))
    out=dict(names=names,maps=maps,model=model)
    raw=json.dumps(out,sort_keys=True,separators=(',',':'))+'\n'
    import gzip
    Path('surfaces.json.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))
    print(len(raw),model['*']['n'],len(model),sum(bool(np.frombuffer(base64.b64decode(s),np.uint8).any()) for s in maps.values()))
    print('DONE')
if __name__=='__main__':train()
