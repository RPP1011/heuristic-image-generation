"""Fit pooled signed silhouettes, registered lightness and color, with no retrieval in the renderer."""
from catalog import polygon
from acquire import filename
from plan import *
from mathops import *
from scipy.ndimage import distance_transform_edt
import io,base64,zlib
N=96
def sign(mask):
    return int(mask[:,:N//2].sum()<mask[:,N//2:].sum())
def aligned(a):
    mask=polygon(a,N)
    return mask[:,::-1].copy() if sign(mask) else mask
def texture(a):
    x,y,w,h=a['bbox']
    A=np.array([[(N-5)/w,0,2-(N-5)*x/w],[0,(N-5)/h,2-(N-5)*y/h]])
    raw=cv.imread(str(filename(a['image_id'])),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    if min(w,h)>N:raw=blur(raw,.37*min(w,h)/N)
    crop=cv.warpAffine(raw,A,(N,N),borderMode=cv.BORDER_REPLICATE)
    mask=polygon(a,N)
    if sign(mask):crop=crop[:,::-1].copy();mask=mask[:,::-1].copy()
    iy,ix=distance_transform_edt(mask==0,return_distances=False,return_indices=True)
    filled=crop[iy,ix]
    return mask,filled
def packed(a,factor):
    return base64.b64encode(zlib.compress(np.clip(np.rint(a*factor),-127,127).astype('i1').tobytes(),6)).decode()
def directions(X,r):
    A=X.astype('d')
    A-=A.mean(0)
    vals,L=np.linalg.eigh(A@A.T)
    L=L[:,::-1][:,:r]
    L*=np.where(L[np.abs(L).argmax(0),np.arange(r)]>=0,1.,-1.)
    return L
def fit_group(rows,selected):
    shape=np.stack([aligned(r) for r in rows])
    fields=np.stack([np.clip(distance(m),-12,12) for m in shape])
    areas=shape.mean((1,2))
    ratios=np.log([r['bbox'][2]/r['bbox'][3] for r in rows])
    X=np.column_stack((fields.reshape(len(rows),-1),ratios*140.,areas*300))
    L=directions(X,3)/np.sqrt(len(rows)-1)
    sf=L.T@X
    mean=fields.mean(0)
    target=distance(outline(mean,areas.mean()))
    samples=[]
    for a in selected:
        mask,rgb=texture(a)
        flow=register(target,distance(mask))
        lab=cv.cvtColor(warp(rgb,flow),cv.COLOR_BGR2Lab).astype('f')-128
        lum=lab[:,:,0]
        # Preserve brightness differences while preventing a single exposure from dominating.
        y=lum[target>0]
        lum[:]=(lum-y.mean())*np.clip(47/(y.std()+1),.72,1.7)+.55*y.mean()
        samples.append(np.r_[lum.ravel(),resize(lab[:,:,1:],24).ravel()])
    T=np.array(samples)
    matrix=directions(T,3)/np.sqrt(len(T)-1)
    compact=np.vstack([T.mean(0),matrix.T@T])
    return dict(n=len(rows),m=len(selected),ids=[r['id'] for r in selected],
        shape=packed(np.concatenate([mean[None],sf[:,:-2].reshape(-1,N,N)]),8),
        aspect=np.r_[ratios.mean(),sf[:,-2]/140].round(5).tolist(),
        coverage=np.r_[areas.mean(),sf[:,-1]/300].round(5).tolist(),
        surface=packed(compact,1),coeff=matrix.round(7).tolist())
def lexicon(bank,labels):
    pairs=defaultdict(Counter)
    freq=Counter()
    totals=Counter()
    layout=defaultdict(list)
    for i,r in bank.items():
        tag=labels.get(str(i),{})
        if not tag:continue
        terms=set()
        for t in r['texts']:
            a,b=features(t);terms.update(a+b)
        freq.update(terms)
        totals.update(tag.keys())
        for name,box in tag.items():layout[name].append(box)
        for k in terms:pairs[k].update(tag.keys())
    words={}
    for term,n in freq.items():
        if n<9:continue
        lifts=[]
        for name,k in pairs[term].items():
            if k<5:continue
            prob=k/(n+12.)
            score=prob*np.log1p((k/(n+1))*len(bank)/totals[name])
            if score>.08:lifts.append((round(float(score),4),name))
        if lifts:words[term]=sorted(lifts,reverse=True)[:4]
    geo={}
    for name,v in layout.items():
        geo[name]=np.quantile(np.array(v),[.2,.5,.8],axis=0).round(4).tolist()
    return words,geo
def main():
    for r in read('sources'):assert sha(filename(r['image']).read_bytes())==r['sha256']
    bank={r['image']:r for r in read('bank')}
    lex,geo=lexicon(bank,read('labels'))
    groups=read('groups')
    selected=read('selected')
    model={}
    for j,(name,blocks) in enumerate(selected.items()):
        fitted=[]
        for ids in blocks:
            parts=next(g for g in groups[name] if ids[0] in [x['id'] for x in g['rows']])
            source={a['id']:a for a in parts['rows']}
            app=[source[i] for i in ids]
            cohort=parts['rows'][:36]
            fit=fit_group(cohort,app)
            fit['mass']=parts['n']
            terms=Counter()
            for a in cohort:
                for cap in bank[a['image_id']]['texts']:terms.update(set(tokens(cap)))
            fit['terms']={k:v for k,v in sorted(terms.items(),key=lambda kv:(-kv[1],kv[0]))[:42] if v>=3}
            fitted.append(fit)
        model[name]=fitted
        if j%10==0:print(j,name,len(fitted),flush=True)
    data=dict(version=1,lex=lex,geometry=geo,classes=model)
    b=json.dumps(data,sort_keys=True,separators=(',',':')).encode()
    with zipfile.ZipFile('motif.zip','w') as z:
        z.writestr(zipfile.ZipInfo('motif.json',date_time=(2020,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(len(model),'categories',sum(map(len,model.values())),'modes',len(lex),'terms',sha(b))
    print('bytes',Path('motif.zip').stat().st_size)
    print('FITTED')
if __name__=='__main__':main()
