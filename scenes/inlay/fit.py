"""Induce a spatial partition and two local detail operations per region."""
import base64,sys,hashlib
import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'fusion'))
import importlib.util
spec=importlib.util.spec_from_file_location("fusion_fit",Path(sys.path[0])/"fit.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
CACHE,fetch,register=prior.CACHE,prior.fetch,prior.register
import zipfile,json,gzip
from concurrent.futures import ThreadPoolExecutor
def cat(root):return b''.join(p.read_bytes() for p in sorted(Path(root).glob('*.chunk')))

def partition(m,x):
    # Seed by distance from the nearest occupied seed in the image graph.
    # Traversing outside is possible but expensive for disconnected components.
    y=np.arange(m.size).reshape(m.shape)
    a=np.r_[y[:-1].ravel(),y[:,:-1].ravel()]
    b=np.r_[y[1:].ravel(),y[:,1:].ravel()]
    flat=np.concatenate([cv2.GaussianBlur(c,(7,7),1.35) for c in x],2).reshape(m.size,-1)
    edge=np.sqrt(np.mean((flat[a]-flat[b])**2,1))
    cost=1+np.minimum(28,(edge/6)**1.45)+22*(~m.ravel()[a]|~m.ravel()[b])
    graph=coo_matrix((cost,(a,b)),shape=(m.size,m.size)).tocsr()
    sizes=cv2.distanceTransform(m.astype('B'),cv2.DIST_L2,5).ravel()
    prior=np.minimum(sizes/6,1)**.55
    start=int(sizes.argmax())
    distance=[]
    for j in range(16):
        distance.append(dijkstra(graph,directed=False,indices=start))
        start=int((np.min(distance,axis=0)*prior).argmax())
    return np.argmin(distance,axis=0).reshape(m.shape)

def learn(group,view):
    _,_,mask,x,_=register(group)
    previous=np.frombuffer(base64.b64decode(view['index']),np.uint8).reshape(mask.shape)
    assert np.array_equal(mask,previous>0)
    labels=partition(mask,x)
    light=x@np.array([.25,.60,.15],dtype='f')
    hf=light-np.stack([cv2.GaussianBlur(y,(17,17),2.8) for y in light])
    # Two alternative band-pass corrections relative to the three-way mean.
    correction=hf-hf.mean(0)
    q=np.rint(np.sqrt(np.abs(correction)/1.4)).clip(0,7)*np.sign(correction)+7
    residual=np.zeros(mask.shape,'B')
    rows=[]
    for j in range(16):
        active=(labels==j)&mask
        energy=np.sqrt((hf[:,active]**2).mean(1))
        primary,other=map(int,(-energy).argsort()[:2])
        residual[active]=(q[primary,active]+16*q[other,active]).astype('B')
        rgb=x[:,active].mean((0,1))
        area=int(active.sum())
        cx,cy=map(float,np.array(np.nonzero(active)).mean(1)[::-1])
        # Favor large, neutral, mid-tone surfaces over details and extreme values.
        neutral=1-(rgb.max()-rgb.min())/255
        tone=1-abs(float(light[:,active].mean())-128)/128
        priority=neutral*tone*(area/mask.sum())**.25/(1+float(energy.mean())/18)
        rows.append(dict(id=j,x=round(cx,2),y=round(cy,2),pixels=area,options=[primary,other],
                         priority=round(float(priority),5),energy=np.round(energy,2).tolist()))
    # Closest prefix to a third of visible pixels. Retain at least two unpainted regions.
    order=sorted(range(16),key=lambda k:-rows[k]['priority'])
    sizes=np.cumsum([rows[k]['pixels'] for k in order])
    count=int(np.argmin(abs(sizes[:14]/mask.sum()-.34)))+1
    for r in rows:r['paint']=r['id'] in order[:count]
    payload=np.stack([labels[mask],residual[mask]],1).astype('B').tobytes()
    return dict(regions=rows,data=base64.b64encode(payload).decode())

def main():
    CACHE.mkdir(exist_ok=True)
    meta=json.loads(Path('../fusion/sources.json').read_text())
    checkpoint=json.loads(gzip.decompress(cat('../fusion/fields')))
    ids={s['instance']:s for views in meta.values() for v in views for s in v['sources']}
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_train2017.json'))
    names={r['id']:r['name'] for r in ann['categories']}
    images={r['id']:r for r in ann['images']}
    rows={r['id']:dict(r,image=images[r['image_id']]) for r in ann['annotations'] if r['id'] in ids}
    del ann
    assert len(rows)==len(ids)
    def recover(key):
        s=ids[key]
        image=rows[key]['image']
        assert image['id']==s['image'] and image['license']==4
        code=image['flickr_url'].split('/')[-1].split('_')[0]
        meta=CACHE/(code+'.json')
        if not meta.exists():
            author_url,number=s['url'].rstrip('/').rsplit('/',1)
            assert number==code
            meta.write_text(json.dumps(dict(title=s['title'],author_name=s['author'],author_url=author_url)))
        result=fetch(rows[key])
        if result is None:raise RuntimeError('Could not retrieve '+image['file_name'])
        src,ratio,a,x=result
        assert src['sha256']==s['sha256']
        if s['mirror']:a,x=a[:,::-1],x[:,::-1]
        return (dict(src,mirror=s['mirror']),ratio,a,x)
    with ThreadPoolExecutor(8) as pool:
        fields=dict(zip(ids,pool.map(recover,ids)))
    model={}
    for name,views in meta.items():
        model[name]=[]
        for j,v in enumerate(views):
            group=[s['instance'] for s in v['sources']]
            assert all(names[rows[k]['category_id']]==name for k in group)
            model[name].append(learn([fields[i] for i in group],checkpoint[name][j]))
        print(name,len(model[name]),flush=True)
    raw=gzip.compress(json.dumps(model,separators=(',',':')).encode(),mtime=0)
    dest=Path('regions');dest.mkdir(exist_ok=True)
    for i,j in enumerate(range(0,len(raw),430000)):
        (dest/f'r{i:02d}.chunk').write_bytes(raw[j:j+430000])
    print('DONE',len(ids),'images',len(raw),'bytes')
if __name__=='__main__':main()
