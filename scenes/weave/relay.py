"""Move a training foreground group into a new setting before independent band synthesis."""
from weave import *
from functools import lru_cache
import base64
SIZE=128
def fit(ids):
    # Compact center-crop masks from COCO train polygons. No validation annotations.
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_train2017.json'))
    images={r['id']:r for r in data['images'] if r['id'] in ids}
    names={r['id']:r['name'] for r in data['categories']}
    db={str(i):[] for i in images}
    for r in data['annotations']:
        i=r['image_id']
        if i not in ids or r['iscrowd']:continue
        h,w=images[i]['height'],images[i]['width']
        a=min(h,w)
        off=np.array([(w-a)//2,(h-a)//2])
        mask=np.zeros((SIZE,SIZE),np.uint8)
        for poly in r['segmentation']:
            contour=np.rint((np.asarray(poly).reshape(-1,2)-off)*(SIZE/a)).astype(np.int32)
            cv.fillPoly(mask,[contour],1)
        if mask.sum()<35:continue
        db[str(i)].append([names[r['category_id']],r['id'],base64.b64encode(cv.imencode('.png',mask)[1]).decode()])
    return db
@lru_cache(1)
def database():return read('masks')
def subjects(i,seed):
    # Apply the same spatial transform to silhouettes as to their source.
    out=[]
    for name,key,encoded in database()[str(i)]:
        raw=np.frombuffer(base64.b64decode(encoded),np.uint8)
        mask=cv.imdecode(raw,0)
        moved=guide(mask.astype('f')*8,SIZE,seed)>4
        if moved.sum()>=48:out.append((name,key,moved))
    return out
def relevant(name,words):
    extra={'person':{'boy','girl','woman','man','player','adult','kid','child','skier','rider','surfer','lady'},
           'sports ball':{'baseball','tennis','soccer'},'motorcycle':{'motorbike'},'couch':{'sofa'}}
    return bool(words&(set(tokens(name))|extra.get(name,set())))
def blend(ids,seed,text):
    shape=guide(image(ids[0]),SIZE,seed)
    ds=[image(i) for i in ids[1:]]
    words=set(tokens(text))
    groups=[subjects(i,seed) for i in ids]
    # Prefer explicitly named instances, then a large intact movable group.
    parts=sorted(groups[0],key=lambda z:(relevant(z[0],words),z[2].sum()),reverse=True)
    if not parts:
        return shape,ds,dict(applied=False,why='no center polygon')
    selected=[parts[0]]
    for s in parts[1:]:
        if relevant(s[0],words) and s[2].sum()>120:selected.append(s)
    mask=np.logical_or.reduce([z[2] for z in selected])
    if not .016<=mask.mean()<=.84:
        return shape,ds,dict(applied=False,why='coverage')
    name=parts[0][0]
    def replacement(j):
        source=guide(ds[j-1],SIZE,seed)
        matching=[m for c,k,m in groups[j] if c==name]
        drop=np.logical_or.reduce(matching) if matching else np.zeros_like(mask)
        return j,source,drop
    j,bg,drop=min([replacement(1),replacement(2)],key=lambda v:abs(v[2].mean()-mask.mean())+.32*float(v[2].mean()>.45))
    if drop.mean()>.65:return shape,ds,dict(applied=False,why='no setting')
    def stats(m):
        y,x=np.where(m)
        return np.array([x.mean(),y.mean()],dtype='f')
    pos=stats(mask)
    rng=np.random.default_rng(seed+109)
    if drop.any():
        target=stats(drop)
        scale=np.clip(np.sqrt(drop.sum()/mask.sum()),.78,1.14)
        cut=cv.dilate(drop.astype('uint8'),np.ones((5,5),np.uint8))
        bg=cv.inpaint(pixels(bg),cut,4,cv.INPAINT_TELEA).astype('f')
    else:
        target=pos+rng.uniform(-10,10,2)
        scale=.89
    drift=np.clip(target-pos,-18,18)
    M=np.column_stack([np.eye(2)*scale,(1-scale)*pos+drift])
    def warp(a):return cv.warpAffine(a,M,(SIZE,SIZE),flags=cv.INTER_LINEAR)
    alpha=warp(mask.astype('f'))
    if alpha.sum()<.75*scale*scale*mask.sum():
        return shape,ds,dict(applied=False,why='crop')
    # A feathered matte with local color adaptation; retain the group's internal arrangement.
    color=warp(shape)
    weight=cv.GaussianBlur(alpha,(0,0),.78)[:,:,None]
    delta=np.clip((bg-color)[alpha>.5].mean(0),-46,46)
    view=weight*(color+.20*delta)+(1-weight)*bg
    return view,ds,dict(applied=True,items=[[n,k] for n,k,m in selected],source=ids[j],
                  foreground=float(alpha.mean()),replacement=float(drop.mean()),affine=M.tolist())
def compose(ids,seed,text):
    g,ds,info=blend(ids,seed,text)
    result,levels=decode(g,ds,seed)
    return result,[info,*levels]
if __name__=='__main__':
    db=fit({r['image'] for r in read('credits')})
    save('masks',db)
    print(len(db),'images')
