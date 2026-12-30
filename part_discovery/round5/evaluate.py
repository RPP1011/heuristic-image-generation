"""Apply an external name to a candidate using separate annotated photos."""
from round5.shared import root,work,data,manifest
from round5.synthesize import distinct,arms
from dataset import target,load
import cv2, numpy as np,hashlib,json
def overlaps(split):
    import sys
    if '--cached-iou' in sys.argv:
        b=(work/(split+'_boxes.npy')).read_bytes()
        assert hashlib.sha256(b).hexdigest()==json.loads((root/'geometry.json').read_text())[split]
        return np.load(root/(split+'_iou.npy'))
    annotations=load('targets');boxes=data(split)[1]
    iou=np.zeros(len(boxes),'f')
    for j,i in enumerate(manifest()[split]):
        m=target(i,annotations).astype('uint8')
        n,labels,stats,_=cv2.connectedComponentsWithStats(m)
        idx=np.flatnonzero(boxes[:,0]==j)
        x,y,s=boxes[idx,1:].T
        for k in range(1,n):
            l,t,w,h,a=stats[k]
            p=cv2.integral((labels[t:t+h,l:l+w]==k).astype('uint8'))
            x1=np.clip(x-l-s//2,0,w);x2=np.clip(x-l+s//2,0,w)
            y1=np.clip(y-t-s//2,0,h);y2=np.clip(y-t+s//2,0,h)
            hit=p[y2,x2]+p[y1,x1]-p[y1,x2]-p[y2,x1]
            iou[idx]=np.maximum(iou[idx],hit/(a+s*s-hit))
    return iou
def freeze():
    # The blind signal is generated from saved models before annotations enter naming.
    evidence={}
    for k in arms:
        d=root/k
        with np.load(d/'draws.npz') as f:
            assert f['imgs'].shape==(len(f['keys']),16,40,40)
            evidence[k]={'n':len(f['keys']),'digest':{}}
        for fname in ['weights','train','prior','members','draws','name','cars','bikes']:
            evidence[k]['digest'][fname]=hashlib.sha256((d/(fname+'.npz')).read_bytes()).hexdigest()
    (root/'frozen.json').write_text(json.dumps(evidence,indent=1))
def top(split,k,keys,iou):
    x=np.load(root/k/(split+'.npz'))
    b=data(split)[1]
    assert len(x['ids'])==len(x['scores'])==len(iou)
    groups=distinct(x['ids'],x['scores'],b[:,0],25)
    report={}
    for key in keys:
        j=groups.get(key,np.empty(0,dtype='i'))
        report[int(key)]=dict(indices=j.tolist(),n=len(j),hits=int((iou[j]>=.2).sum()),overlap=float(iou[j].sum()/25.))
    return report
def name():
    freeze()
    iou=overlaps('name')
    np.save(root/'name_iou.npy',iou)
    ranking={}
    for arm in arms:
        keys=np.load(root/arm/'prior.npz')['keys']
        report=top('name',arm,keys,iou)
        ranking[arm]=sorted(report,key=lambda k:(-report[k]['overlap'],k))
        (root/arm/'rank.json').write_text(json.dumps(report))
    (root/'ranking.json').write_text(json.dumps(ranking,indent=1))
    print('locked',[(k,v[0]) for k,v in ranking.items()])
def evaluate():
    ranking=json.loads((root/'ranking.json').read_text())
    out={}
    for split in ['name','cars','bikes']:
        if split=='name':v=np.load(root/'name_iou.npy')
        else:
            v=overlaps(split);np.save(root/(split+'_iou.npy'),v)
        b=data(split)[1]
        hi=np.zeros(len(manifest()[split]))
        np.maximum.at(hi,b[:,0],v)
        info={'annotations':len(hi),'proposals':len(v),'positive_windows':int((v>=.2).sum()),'possible_photos':int((hi>=.2).sum()),'mean':float(v.mean()),'arms':{}}
        for k in arms:
            key=ranking[k][0]
            report=top(split,k,[key],v)[key]
            info['arms'][k]=dict(key=key,**report)
        out[split]=info
        print(split,info['possible_photos'],info['positive_windows']/len(v),[(k,p['hits'],round(p['overlap'],3)) for k,p in info['arms'].items()])
    (root/'scores.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
    name();evaluate()
