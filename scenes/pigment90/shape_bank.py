"""Compact, photo-disjoint shape library and a fixed set of challenge examples."""
from collections import Counter,defaultdict
from functools import lru_cache
from plan import read,save,sha
import cv2 as cv,numpy as np,zipfile,random
from pathlib import Path
N=32
def held(i):
    return int(sha(('infill88/'+str(i)).encode())[:6],16)%5==0
def fit():
    rows=read('pieces')
    classes=sorted({q['kind'] for r in rows for q in r['parts']})
    info=[];bits=[];examples=defaultdict(list)
    with zipfile.ZipFile('pieces.zip') as bank:
        for r in rows:
            i=r['id']
            label=cv.imdecode(np.frombuffer(bank.read(str(i)+'.png'),np.uint8),0)
            for q in r['parts']:
                x,y,w,h=q['rect']
                if min(w,h)<12 or q['area']<325:continue
                if held(i):
                    if q['area']>=1800 and not q['cut'] and q['solid']>=.93 and min(w,h)>=35:
                        examples[q['kind']].append(dict(source=i,region=q['idx'],rect=q['rect'],kind=q['kind']))
                    continue
                m=(label[y:y+h,x:x+w]==q['idx']).astype('f')
                m=cv.resize(m,(N,N),interpolation=cv.INTER_AREA)
                if (m>.4).sum()<45:continue
                bits.append(np.packbits(m>.4))
                info.append([classes.index(q['kind']),i,q['idx'],x,y,w,h,q['cut'],round(1000*q['solid']),q['area']])
    rng=random.Random(8800);test=[];seen=set()
    counts=Counter(row[0] for row in info)
    for name in sorted(examples,key=lambda k:len(examples[k])):
        if counts[classes.index(name)]<6:continue
        candidates=examples[name];rng.shuffle(candidates)
        n=0
        for q in candidates:
            if q['source'] in seen:continue
            test.append(q);seen.add(q['source']);n+=1
            if n==7:break
    assert all(held(q['source']) for q in test) and all(not held(q[1]) for q in info)
    save('challenge',test)
    np.savez_compressed('shapes.npz',info=np.array(info,'i'),labels=np.array(classes),bits=np.stack(bits))
    stats=dict(train=len(info),images=len(set(q[1] for q in info)),categories=len(counts),
               test=len(test),test_classes=len(set(q['kind'] for q in test)),sha=sha(Path('shapes.npz').read_bytes()))
    save('shape_fit',stats);print(stats)
class Shapes:
    def __init__(self):
        with np.load('shapes.npz',allow_pickle=False) as z:
            self.rows=z['info'];self.labels=z['labels'].tolist()
            a=np.unpackbits(z['bits'],axis=1).reshape(-1,N,N)
        self.small=np.concatenate([a,a[:,:,::-1]],0).reshape(2*len(a),-1).astype('f')
        self.by={label:np.flatnonzero(self.rows[:,0]==j) for j,label in enumerate(self.labels)}
    def nearest(self,kind,visible,unknown,blocked,limit=7):
        ids=self.by[kind];ids=ids[~np.isin(self.rows[ids,1],list(blocked))]
        if not len(ids):return []
        def flat(x):return cv.resize(x.astype('f'),(N,N),interpolation=cv.INTER_AREA).ravel()
        part=flat(visible);known=1-flat(unknown)
        x=self.small[np.r_[ids,ids+len(self.rows)]]
        hits=x@part
        iou=hits/np.maximum(1,part.sum()+x@known-hits)
        h,w=visible.shape
        r=self.rows[ids]
        prior=.115*np.abs(np.log((r[:,5]/r[:,6])/(w/h)))+.046*r[:,7]+.23*(1-r[:,8]/1000)+.05*np.maximum(0,1-r[:,9]/6200)
        score=iou-np.tile(prior,2)
        used=set();out=[]
        for j in np.argsort(-score,kind='stable'):
            k=int(ids[j%len(ids)])
            _,source,region,x0,y0,width,height,*_=self.rows[k].tolist()
            if source in used:continue
            used.add(source)
            out.append(dict(source=source,region=region,rect=[x0,y0,width,height],flip=bool(j>=len(ids)),score=round(float(score[j]),6)))
            if len(out)==limit:break
        return out
@lru_cache(1)
def shapes():return Shapes()
if __name__=='__main__':fit()
