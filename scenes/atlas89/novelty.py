"""Global nearest bank photograph, foreground reuse after placement, and extent of exact group reuse."""
import sys,numpy as np,cv2 as cv
from pathlib import Path
from collections import Counter
from plan import read,save,sha
from paint import raw
from atlas import quilt
from manifest import METHODS

def windows(x):
    return x.reshape(64,16,64,16).transpose((0,2,1,3)).reshape((-1,256)).astype('f')
def detail(im,p):
    # Compare finished pixels with the unmodified, registered training source at that exact location.
    base=np.zeros_like(im)
    ids=np.zeros(im.shape[:2],'uint8')
    cache={}
    if p.get('atlas'):
        _,lab,_=quilt(p)
        base=np.zeros((192,192,3),'uint8')
        for j,r in enumerate(p['atlas']['sources']):
            a,b,w,h=[u*16 for u in r['source']]
            x,y=[u*16 for u in r['dest'][:2]]
            chip=cv.resize(cv.imread(f"photos/{r['id']}.jpg"),(192,192),interpolation=cv.INTER_AREA)
            keep=lab[y:y+h,x:x+w]==j+1
            base[y:y+h,x:x+w][keep]=chip[b:b+h,a:a+w][keep]
        ids=cv.resize(lab,(1024,1024),interpolation=cv.INTER_NEAREST)
        base=cv.resize(cv.resize(base,(240,240),interpolation=cv.INTER_CUBIC),(1024,1024),interpolation=cv.INTER_CUBIC)
    for j,t in sorted(enumerate(p['layers']),key=lambda q:(q[1]['depth'],q[0])):
        i=t['source']
        if i not in cache:cache[i]=(cv.imread(f'photos/{i}.jpg'),raw(p,i)[1])
        rgb,lab=cache[i]
        x,y,w,h=t['rect'];s=t['extent']*1024/max(w,h)
        W,H=max(1,round(w*s)),max(1,round(h*s))
        a=round(1024*t['x']-W/2);b=round(1024*t['y']-H/2)
        assert 0<=a<=1024-W and 0<=b<=1024-H
        valid=cv.resize((lab[y:y+h,x:x+w]==t['region']).astype('f'),(W,H),interpolation=cv.INTER_LINEAR)>.5
        chip=cv.resize(rgb[y:y+h,x:x+w],(W,H),interpolation=cv.INTER_CUBIC)
        ids[b:b+H,a:a+W][valid]=j+1
        base[b:b+H,a:a+W][valid]=chip[valid]
    def lum(x):
        v=windows(cv.cvtColor(x,cv.COLOR_BGR2GRAY))
        return v-v.mean(1,keepdims=True)
    parts=windows(ids)
    x=lum(im);y=lum(base)
    keep=(parts.min(1)>0)&(np.ptp(parts,axis=1)==0)&(y.std(1)>=5)&(x.std(1)>=5)
    x=x[keep];y=y[keep]
    sim=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    return [len(sim),int((sim>=.95).sum()),int((sim>=.995).sum()),float((ids>0).mean())]

def run():
    ids=sorted({q['image'] for q in read('sources')+read('extra_sources')})
    def small(im):return cv.resize(im,(32,32),interpolation=cv.INTER_AREA).astype('f')/255
    bank=np.stack([small(cv.imread(f'photos/{i}.jpg')) for i in ids])
    y=np.stack([bank,bank[:,:,::-1]],1).reshape(2*len(ids),-1)
    yy=(y*y).sum(1)
    out=[]
    for g in ['fresh','natural']:
        hh=read(g+'_hashes')
        for m in METHODS:
            plans=read(g+'_'+m) if m!='reference' else {}
            shots=[];rows=[]
            for k,(digest,_) in sorted(hh[m].items()):
                b=Path(g,m,k+'.png').read_bytes();assert sha(b)==digest
                im=cv.imdecode(np.frombuffer(b,np.uint8),1);shots.append(small(im).ravel())
                row=dict(key=k,group=g,method=m);rows.append(row)
                if plans:
                    p=plans[k];ls=p['layers'];row['source_ids']=p['sources']
                    row['intact']=len(ls)>1 and len(p['sources'])==1
                    row['linked']=len(ls)>len(p['sources'])
                    row['layers']=len(ls)
                    row['back']=[v['id'] for v in (p['backdrop'] or {}).get('sources',[])]
                    row['tiles']=[v['id'] for v in p.get('atlas',{}).get('sources',[])]
                    if m in ('atlas','lexical','infill','visual'):row['reuse']=detail(im,p)
            x=np.stack(shots)
            d=np.sqrt(np.maximum(0,((x*x).sum(1)[:,None]+yy[None,:]-2*x@y.T)/x.shape[1]))
            for row,line in zip(rows,d):
                j=int(line.argmin());row.update(nearest=ids[j//2],distance=round(float(line[j]),7),flip=bool(j%2))
            out.extend(rows)
            print(g,m,flush=True)
    save('novelty_rows',out)
def report():
    out={}
    raw_rows=read('novelty_rows')
    for m in METHODS:
        rows=[q for q in raw_rows if q['method']==m]
        assert len(rows)==256
        d=[v['distance'] for v in rows]
        r=out[m]=dict(near=sum(t<.05 for t in d),min_p10_p50=np.percentile(d,[0,10,50]).round(6).tolist())
        if m!='reference':
            uses=Counter(i for q in rows for i in q['source_ids'])
            tiles=Counter(i for q in rows for i in q['tiles'])
            r.update(tile_ids=len(tiles),most_common_tiles=tiles.most_common(3),uses_tiles=sum(tiles.values()),
                     tile_nearest=sum(q['nearest'] in q['tiles'] for q in rows),unique=len(uses),top=uses.most_common(4),uses=sum(uses.values()),
                     fg_nearest=sum(q['nearest'] in q['source_ids'] for q in rows),
                     bg_nearest=sum(q['nearest'] in q['back'] for q in rows),
                     empty=sum(q['layers']==0 for q in rows),multi=sum(q['layers']>1 for q in rows),
                     linked=sum(q['linked'] for q in rows),intact=sum(q['intact'] for q in rows))
        if 'reuse' in rows[0]:
            n,a,b,pix=np.sum([q['reuse'] for q in rows],axis=0)
            r.update(patches=int(n),corr95=round(float(a/n),6),corr995=round(float(b/n),6),coverage=round(float(pix/len(rows)),5))
    save('novelty',out)
    print(out['atlas'])
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
