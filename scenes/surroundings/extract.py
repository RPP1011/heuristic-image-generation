"""Learn surface and backdrop labels from human panoptic masks, without RGB images."""
import json,zipfile,shutil,gzip,hashlib,sys
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)

# Each annotation maps to at most one horizontal and one background family.
BASE={
'grass':'grass-merged playingfield','earth':'dirt-merged gravel','sand':'sand',
'water':'sea river water-other','snow':'snow','road':'road railroad',
'paving':'pavement-merged platform stairs','floor':'floor-other-merged',
'wood':'floor-wood','rug':'rug-merged','table':'table-merged counter dining_table',
'cloth':'blanket towel pillow couch bed'}
BACK={'sky':'sky-other-merged','trees':'tree-merged flower','mountain':'mountain-merged rock-merged',
'city':'building-other-merged house roof bridge','fence':'fence-merged net',
'wall':'wall-other-merged ceiling-merged door-stuff','brick':'wall-brick','stone':'wall-stone',
'panels':'wall-wood','tiles':'wall-tile','window':'window-other window-blind curtain mirror-stuff',
'storage':'cabinet-merged shelf'}
def path(split):return 'annotations/panoptic_'+split+'2017'
def lookup(info,classes,groups):
    names={s.replace('_',' '):j for j,g in enumerate(groups.values(),1) for s in g.split()}
    return {s['id']:names.get(classes[s['category_id']]['name'],0) for s in info}
def vote(x,weight,n):
    a=np.bincount(x.ravel(),weights=weight.ravel(),minlength=n+1)
    a[0]=0
    return int(a.argmax()) if a.max()>=weight.sum()*.035 else 0

def label(pic,info,classes):
    obj=max((s for s in info if classes[s['category_id']]['isthing'] and not s['iscrowd']),
            key=lambda s:s['area'],default=None)
    if obj is None:return (0,0,0)
    # Approximate the bottom boundary in every occupied column on a fixed grid.
    a=cv2.resize(pic,(48,48),interpolation=cv2.INTER_NEAREST).astype('i')
    raw=a[:,:,2]+256*a[:,:,1]+65536*a[:,:,0]
    ids,inv=np.unique(raw,return_inverse=True)
    def convert(groups):
        index=lookup(info,classes,groups)
        return np.array([index.get(k,0) for k in ids])[inv].reshape(48,48)
    fg=raw==obj['id']
    if fg.sum()<6:return (0,0,0)
    bottom=47-fg[::-1].argmax(0)
    active=fg.any(0)
    h=bottom[active].max()
    y,x=np.ogrid[:48,:48]
    gap=y-bottom[None,:]
    near=(gap>0)&(gap<=6)&active[None,:]&(bottom[None,:]>=h-9)
    # At the image edge there may be no visible contact. Back off to a lower band.
    w=.52*(y>=35)+.75*(abs(y-h)<6)+near*8.
    w=w*(~fg)
    edge=(cv2.dilate(fg.astype('uint8'),np.ones((9,9),'uint8'))>0)&(~fg)
    top=(1.35*(y<19)+.6*(y<30)+2.7*edge*(y<h-2))*(~fg)
    g=convert(BASE)
    lo=vote(g,w,len(BASE))
    hi=vote(convert(BACK),top,len(BACK))
    # Estimate the visible back edge of this material from its upper decile.
    start=round(np.percentile(np.nonzero(g==lo)[0],10)*1024/48) if lo else 0
    return lo,hi,start

def process(args):
    split,rows,cats=args
    results={}
    with zipfile.ZipFile(split+'.zip') as z:
        for r in rows:
            buf=z.read('panoptic_'+split+'2017/'+r['file_name'])
            img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            results[r['image_id']]=label(img,r['segments_info'],cats)
    return results

def extract(split):
    with zipfile.ZipFile('masks.zip') as a:
        data=json.loads(a.read(path(split)+'.json'))
        dst=Path(split+'.zip')
        if not dst.exists():
            with a.open(path(split)+'.zip') as src,dst.open('wb') as out:shutil.copyfileobj(src,out)
    cats={c['id']:c for c in data['categories']}
    missing={s.replace('_',' ') for groups in (BASE,BACK) for group in groups.values() for s in group.split()}-{c['name'] for c in cats.values()}
    print('unused names',missing,flush=True)
    from concurrent.futures import ProcessPoolExecutor
    rows=sorted(data['annotations'],key=lambda r:r['image_id'])
    n=6 if split=='train' else 2
    with ProcessPoolExecutor(max_workers=n) as pool:
        result={}
        for block in pool.map(process,[(split,rows[k::n],cats) for k in range(n)]):
            result.update(block)
            print(split,len(result),flush=True)
    return dict(sorted(result.items()))

def main():
    with zipfile.ZipFile('anno.zip') as a:
        caps=json.loads(a.read('annotations/captions_val2017.json'))['annotations']
    val=extract('val')
    # One caption per image, chosen using its annotation ID alone.
    keep={}
    for c in sorted(caps,key=lambda r:r['id']):
        i=c['image_id']
        if i in val and i not in keep and any(val[i][:2]):keep[i]=[c['caption'],*val[i][:2]]
    Path('validation.json').write_text(json.dumps(keep,separators=(',',':'))+'\n')
    train=extract('train')
    assert not train.keys()&val.keys()
    raw=b''.join(p.read_bytes() for p in sorted(Path('../frames/checkpoint').glob('*.chunk')))
    frames=json.loads(gzip.decompress(raw))['frames']
    rows=np.array([train.get(r[0],(0,0,0)) for r in frames])
    out=dict(base=list(BASE),back=list(BACK),classes=[],mapping='',frameCount=len(rows))
    for j,name in enumerate(BASE,1):
        positions=rows[rows[:,0]==j,2]
        out['classes'].append([name,len(positions),round(float(np.median(positions))) if len(positions) else 500])
    # One character per training scene. 13 choices including missing for each axis.
    import base64
    out['mapping']=base64.b64encode((rows[:,0]*13+rows[:,1]).astype('uint8').tobytes()).decode()
    print(out['classes'],np.bincount(rows[:,1]),len(keep))
    Path('surface.tmp').write_text(json.dumps(out,separators=(',',':'))+'\n')
    Path('surface.tmp').replace('surface.json')
    print(hashlib.sha256(Path('surface.json').read_bytes()).hexdigest())
if __name__=='__main__':main()
