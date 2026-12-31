"""Estimate appearance operators from bags of image pixels and training captions."""
from pathlib import Path
from collections import Counter,defaultdict
import cv2 as cv,numpy as np,json,zipfile,re
from photos import inventory
from extract import BAN
from plan import save,sha
cv.setNumThreads(1)
HUES='red orange yellow green blue purple pink black white brown gray beige gold silver turquoise'.split()
MATERIALS='wooden metallic plastic glass fluffy rubber fabric leather stone brick woolen'.split()
ALIASES=dict(grey='gray',golden='gold',wood='wooden',metal='metallic',steel='metallic',
    plush='fluffy',furry='fluffy',fuzzy='fluffy',cloth='fabric',cotton='fabric',wool='woolen')
def measure(rgb):
    lab=cv.cvtColor(rgb,cv.COLOR_BGR2LAB)
    # Odd chromatic bin counts keep achromatic pixels in one bin.
    l,a,b=lab.astype('i').transpose(2,0,1)
    codes=((l//16)*17+np.clip((a-128+8)//16+8,0,16))*17+np.clip((b-128+8)//16+8,0,16)
    hist=np.bincount(codes.ravel(),minlength=16*17**2).astype('d')
    hist/=hist.sum()
    grey=l.astype('f')
    sig=[]
    for scale in (1.,2.6,6.,14.):
        low=cv.GaussianBlur(grey,(0,0),scale)
        sig.append(float(np.sqrt(np.mean((grey-low)**2))))
        grey=low
    return hist,np.r_[np.percentile(l,[5,25,50,75,95]),sig]
def fit():
    items=inventory();caps=defaultdict(list)
    with zipfile.ZipFile('anno.zip') as z:
        for q in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if q['image_id'] in items:caps[q['image_id']].append(q['caption'])
    images=[];hist=[];stats=[];counts=[]
    for i in sorted(items):
        if any(re.search(BAN,s,re.I) for s in caps[i]):continue
        tags=Counter(k for s in caps[i] for k in sorted({ALIASES.get(w,w) for w in re.findall('[a-z]+',s.lower())}))
        im=Path('photos',str(i)+'.jpg').read_bytes()
        assert sha(im)==items[i]['sha256']
        image=cv.resize(cv.imdecode(np.frombuffer(im,np.uint8),1),(160,160),interpolation=cv.INTER_AREA)
        h,s=measure(image)
        images.append(i);hist.append(h);stats.append(s);counts.append(tags)
    x=np.array(hist);base=x.mean(0);y=np.array(stats);mu=y.mean(0)
    l,a,b=np.indices((16,17,17)).reshape(3,-1)
    lab=np.stack([l*16+8,np.clip((a-8)*16+128,0,255),np.clip((b-8)*16+128,0,255)],1)
    colors=cv.cvtColor(lab.astype('uint8')[None],cv.COLOR_LAB2BGR)[0].astype('d')
    out={}
    for w in HUES+MATERIALS:
        count=np.array([row[w] for row in counts])
        weight=count**1.35
        if not weight.sum():continue
        mass=weight@x/weight.sum()
        # Select the colors where a caption term contributes excess probability.
        excess=np.maximum(0,mass-base)
        score=excess/(base+.00055)**.68
        if w in HUES:
            # Constrain saturation only. There are no RGB hue targets here.
            chroma=np.linalg.norm(lab[:,1:]-128,axis=1)
            if w in ('white','gray','black','silver'):score*=np.exp(-.5*(chroma/9)**2)
            elif w!='beige':score*=np.minimum(1,chroma/38)**1.35
        order=np.argsort(-score,kind='stable')[:32]
        # Smooth over neighboring Lab bins, preferring chromatic agreement across light levels.
        d=(lab[order,None,:]-lab[None,order,:])/np.array([44,17,17])
        kernel=np.exp(-.5*(d*d).sum(2))
        values=score[order]**2
        peak=np.argmax(np.sqrt(score[order])*(kernel@values))
        values*=kernel[peak]
        if values.sum()==0:continue
        tone=np.average(colors[order],weights=values,axis=0)
        scale=(weight@y+4*mu)/(weight.sum()+4)
        out[w]=dict(bgr=np.rint(tone).astype(int).tolist(),levels=scale[:5].round(3).tolist(),
            spectrum=scale[5:].round(4).tolist(),images=int(sum(count>0)),mentions=int(count.sum()),
            strongest=[images[j] for j in np.argsort(-weight,kind='stable')[:5] if weight[j]])
    report=dict(n=len(x),terms=out,levels=mu[:5].round(3).tolist(),spectrum=mu[5:].round(4).tolist())
    save('pigments',report)
    for w,v in out.items():print(w,v['images'],v['bgr'])
if __name__=='__main__':fit()
