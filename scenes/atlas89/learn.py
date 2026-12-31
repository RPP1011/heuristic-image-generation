"""Learn a spatial visual vocabulary from photographs and their captions only."""
import cv2 as cv, numpy as np,re,zipfile,json
from pathlib import Path
from collections import Counter,defaultdict
from plan import read,save,sha
from photos import inventory
from extract import BAN
cv.setNumThreads(1)
D=12
N=192
K=384
STOP=set("there some that this with one two three her his their they are for from and many several being into onto very image photo picture scene showing other another shown these those which the has it its while there together about just appears what seems like outside looking look looks see front next above near behind beside sitting standing over under along small big large much really group bunch couple down side each around holding".split())
def terms(s):
    out=set()
    for w in re.findall('[a-z]+',s.lower()):
        if len(w)<3 or w in STOP:continue
        if len(w)>4 and w.endswith('ies'):w=w[:-3]+'y'
        elif len(w)>3 and w.endswith('s') and not w.endswith(('ss','us','is')):w=w[:-1]
        out.add(w)
    return sorted(out)
def withheld(i):return int(sha(('atlas89/'+str(i)).encode())[:8],16)%5==0
def photos():
    captions=defaultdict(list)
    items=inventory()
    with zipfile.ZipFile('anno.zip') as z:
        for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if r['image_id'] in items:captions[r['image_id']].append(r['caption'])
    for i in sorted(items):
        lines=captions[i]
        if any(re.search(BAN,s,re.I) for s in lines):continue
        buf=Path(f'photos/{i}.jpg').read_bytes()
        assert sha(buf)==items[i]['sha256']
        img=cv.resize(cv.imdecode(np.frombuffer(buf,np.uint8),1),(N,N),interpolation=cv.INTER_AREA)
        b=cv.imencode('.webp',img,[cv.IMWRITE_WEBP_QUALITY,81])[1].tobytes()
        yield i,b,Counter(w for s in lines for w in terms(s))
def features(b):
    rgb=cv.imdecode(np.frombuffer(b,np.uint8),1)
    lab=cv.cvtColor(rgb,cv.COLOR_BGR2LAB).astype('f')
    grey=lab[:,:,0]
    u=cv.Sobel(grey,cv.CV_32F,1,0)/8;v=cv.Sobel(grey,cv.CV_32F,0,1)/8
    mag,theta=cv.cartToPolar(u,v)
    bins=np.int32(theta*6/np.pi)%6
    angle=np.eye(6,dtype='f')[bins]*np.minimum(65,mag)[:,:,None]
    def pool(x):return cv.resize(x,(D,D),interpolation=cv.INTER_AREA)
    avg=pool(lab);std=np.sqrt(np.maximum(0,pool(lab*lab)-avg*avg))
    edge=np.sqrt(pool(angle))
    big=cv.GaussianBlur(avg,(5,5),1.15)
    texture=cv.GaussianBlur(edge,(5,5),1.15)
    return np.concatenate([avg,std,edge,big,texture],axis=-1).reshape(D*D,-1)
def closest(x,c):
    result=[];bias=.5*(c*c).sum(1)
    for a in range(0,len(x),4096):
        result.append(np.argmax(x[a:a+4096]@c.T-bias,1))
    return np.concatenate(result)
def fit():
    ids=[];wc=[];xs=[];df=Counter()
    with zipfile.ZipFile('tiles.zip','w') as z:
        for i,b,w in photos():
            if withheld(i):continue
            z.writestr(zipfile.ZipInfo(f'{i}.webp'),b)
            ids.append(i);wc.append(w);df.update(w.keys());xs.append(features(b))
    print(len(ids),'PHOTOS',flush=True)
    vocab=sorted(w for w,v in df.items() if v>=3)
    words={k:j for j,k in enumerate(vocab)}
    counts=np.zeros((len(ids),len(vocab)),np.uint8)
    for j,row in enumerate(wc):
        for w,n in row.items():
            if w in words:counts[j,words[w]]=n
    x=np.concatenate(xs);avg=x.mean(0,dtype='d').astype('f')
    std=x.std(0,dtype='d').astype('f')
    std/=np.array([1.5,1.8,1.8,1,.68,.68]+[.64]*6+[1.1,1.3,1.3]+[.54]*6,'f')
    x=np.clip((x-avg)/std,-5,5)
    rng=np.random.default_rng(8901)
    train=x[rng.choice(len(x),min(len(x),42000),replace=False)]
    centers=train[:K].copy()
    for _ in range(12):
        labels=closest(train,centers)
        for j in range(K):
            part=train[labels==j]
            if len(part):centers[j]=part.mean(0)
    codes=closest(x,centers).reshape(len(ids),D,D).astype('uint16')
    freq=np.stack([np.bincount(v.ravel(),minlength=K) for v in codes]).astype('f')
    hist=np.sqrt(freq);hist/=hist.sum(1,keepdims=True)
    base=hist.mean(0)
    weight=np.sqrt(counts.astype('f'))
    support=weight.sum(0)
    density=weight.T@hist
    # Smooth toward the marginal patch frequency. Downweight rare, noisy associations.
    log=np.log((density+base*12)/((support[:,None]+12)*base))
    reliability=np.sqrt(support[:,None]/(support[:,None]+9))
    lift=np.clip(log,-1,1.7)*reliability
    np.savez_compressed('vocab.npz',ids=np.array(ids,'i'),words=vocab,counts=counts,codes=codes,
        avg=avg,std=std,centers=centers,lift=lift,base=base)
    report=dict(train=len(ids),words=len(vocab),clusters=K,minimum_photos=3,
        tiles=sha(Path('tiles.zip').read_bytes()),vocab=sha(Path('vocab.npz').read_bytes()))
    save('learned',report);print(report)
if __name__=='__main__':fit()
