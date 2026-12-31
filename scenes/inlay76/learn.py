"""Learn reusable alpha masks on four illustration families, encode the fifth as short programs."""
from fit import image,save,GROUPS
from glaze import swatch,index,cv,np,N
from pathlib import Path
import json,zipfile,hashlib,re,sys
from sklearn.cluster import MiniBatchKMeans
from collections import Counter
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

D=24
FAMILIES=['fluent','tw','noto']
def codepoint(s):
    return '-'.join(x.lower().lstrip('0') or '0' for x in re.split('[-_ ]',s) if x.lower()!='fe0f')
def collect():
    originals=zipfile.ZipFile('fluent.zip')
    codes={}
    for k in originals.namelist():
        if k.endswith('/metadata.json'):
            m=json.loads(originals.read(k))
            codes[m['cldr'].lower()]=codepoint(m['unicode'])
    tw=zipfile.ZipFile('tw.zip');nt=zipfile.ZipFile('noto.zip')
    lookup=[{codepoint(Path(k).stem.replace('emoji_u','')):k for k in z.namelist()
           if '/svg/' in k and k.endswith('.svg') and not '/third_party/' in k}
           for z in (tw,nt)]
    def suffix(z,key):return z.read(next(n for n in z.namelist() if n.endswith(key)))
    notice=Path('FLUENT-LICENSE.txt').read_bytes()+b'\n'+suffix(tw,'/LICENSE-GRAPHICS')+b'\n'+suffix(nt,'/svg/LICENSE')+b'\n'+Path('APACHE.txt').read_bytes()
    Path('NOTICES.txt').write_bytes(('Adapted and decomposed for Inlay, including color and silhouette changes.\n'
        'Microsoft Fluent Emoji, MIT https://github.com/microsoft/fluentui-emoji/tree/'+originals.comment.decode()+'\n'
        'Twemoji graphics by Twitter, Inc. and other contributors, CC BY 4.0 https://github.com/jdecked/twemoji/tree/'+tw.comment.decode()+'\n'
        'Google Noto Emoji SVG, Apache 2.0 https://github.com/googlefonts/noto-emoji/tree/'+nt.comment.decode()+'\n').encode()+notice)
    meta={}
    with zipfile.ZipFile('sources76.zip','w') as out:
        for label,r in index().items():
            c=codes[label]
            views=['fluent']
            for name,z,table in zip(['tw','noto'],[tw,nt],lookup):
                if c not in table:continue
                im=image(z,table[c])
                if np.sum(im[:,:,3]>127)<200:continue
                views.append(name)
                save(out,r['id']+'-'+name+'.png',cv.imencode('.png',im,[cv.IMWRITE_PNG_COMPRESSION,9])[1].tobytes())
            meta[label]=dict(id=r['id'],group=r['group'],code=c,views=views)
    Path('views.json').write_text(json.dumps(meta,sort_keys=True,indent=1)+'\n')
    print('views',Counter(len(v['views']) for v in meta.values()),flush=True)
def source(label,name):
    if name=='fluent':return swatch(label)
    with zipfile.ZipFile('sources76.zip') as z:
        b=z.read(index()[label]['id']+'-'+name+'.png')
    return cv.imdecode(np.frombuffer(b,np.uint8),-1)

def rect(m):
    x,y,w,h=cv.boundingRect(m)
    return (x,y,w,h),m[y:y+h,x:x+w]
def normalize(a):return cv.resize(a.astype('f'),(D,D),interpolation=cv.INTER_AREA)
def split(m,left,top,color,depth=0):
    # Cuts favor narrow bridges, and stop on small or compact components.
    (x,y,w,h),a=rect(m);x+=left;y+=top
    n=int(a.sum())
    if n<7:return []
    if n>155 and max(h,w)>23 and depth<3 and n/(w*h)<.67:
        axis=int(w>=h)
        v=a if axis else a.T
        u=v.sum(0)
        j=np.arange(len(u))
        penalty=(u+1)*(1+2*np.abs((j+.5)/len(u)-.5))
        cum=u.cumsum()
        valid=(cum>n*.19)&(cum<n*.81)&(j>2)&(j<len(u)-3)
        if valid.any():
            k=int(np.argmin(np.where(valid,penalty,1e8)))+1
            if u[k-1]<.52*v.shape[0] or n/(w*h)<.42:
                b,c=(a[:,:k],a[:,k:]) if axis else (a[:k],a[k:])
                return split(b,x,y,color,depth+1)+split(c,x+k*axis,y+k*(1-axis),color,depth+1)
    return [(n,[x,y,w,h]+color,normalize(a))]

def segments(key):
    label,name=key
    im=source(label,name)
    shape=(im[:,:,3]>=128).astype('uint8')
    color=im[:,:,:3]
    v=color[shape>0].astype('f')
    cv.setRNGSeed(76223)
    _,labels,pal=cv.kmeans(v,10,None,(cv.TERM_CRITERIA_MAX_ITER,9,.5),1,cv.KMEANS_PP_CENTERS)
    bins=np.full(shape.shape,-1,np.int16);bins[shape>0]=labels.ravel()
    # Join palette entries that differ only by antialiasing.
    for i,c in enumerate(pal):
        if i and np.min(np.linalg.norm(pal[:i]-c,axis=1))<18:
            bins[bins==i]=np.argmin(np.linalg.norm(pal[:i]-c,axis=1))
    parts=[]
    for i in range(len(pal)):
        a=(bins==i).astype('uint8')
        if not a.any():continue
        n,lab,stats,_=cv.connectedComponentsWithStats(a,8)
        for j in range(1,n):
            x,y,w,h,area=stats[j]
            if area<8:continue
            sub=(lab[y:y+h,x:x+w]==j).astype('uint8')
            hue=np.median(color[y:y+h,x:x+w][sub>0],0).astype(int).tolist()
            # A later mark can overpaint an internal detail, so fill enclosed
            # islands covered by smaller components, never transparent holes.
            outer=cv.findContours(sub,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            filled=cv.drawContours(np.zeros_like(sub),outer,-1,1,-1)&shape[y:y+h,x:x+w]
            if filled.sum()<1.55*area:sub=filled
            parts.extend(split(sub,int(x),int(y),hue))
    parts.sort(key=lambda p:-p[0])
    return key,parts[:64]

def train():
    info=json.loads(Path('views.json').read_text())
    keys=[(k,n) for k,r in info.items() for n in r['views']]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:allparts=dict(pool.map(segments,keys,chunksize=6))
    print('segmented',len(keys),sum(map(len,allparts.values())),flush=True)
    programs={l:{} for l in info}
    stats={}
    with zipfile.ZipFile('inlay.zip','w') as z:
        save(z,'NOTICES.txt',Path('NOTICES.txt').read_bytes())
        for gi,group in enumerate(GROUPS):
            base=[];held=[]
            for k,v in allparts.items():
                if info[k[0]]['group']==group:held.append(k)
                else:base.extend([t[2] for t in v])
            X=np.array(base,dtype='f').reshape(-1,D*D)
            # Average shapes over many drawings. Neither the target family nor
            # any alternate drawing of its subjects contributes to these masks.
            km=MiniBatchKMeans(n_clusters=128,batch_size=1024,n_init=1,max_iter=24,random_state=76201+gi)
            bank=km.fit(X).cluster_centers_.reshape(-1,D,D)
            bank=np.clip(np.rint(bank*255),0,255).astype('uint8')
            save(z,group+'.bin',bank.tobytes())
            poses=np.stack([np.rot90(bank,r,axes=(1,2)) for r in range(4)]+
                [np.rot90(bank[:,:,::-1],r,axes=(1,2)) for r in range(4)])
            A=poses.reshape(-1,D*D).astype('f')/255
            spread=(A*A).sum(1)
            data=[p[2] for k in held for p in allparts[k]]
            nearest=[];err=[]
            for i in range(0,len(data),512):
                y=np.stack(data[i:i+512]).reshape(-1,D*D)
                dist=spread[None,:]-2*y@A.T+(y*y).sum(1)[:,None]
                nearest.extend(dist.argmin(1).tolist())
                err.extend(np.maximum(0.,dist.min(1)/(D*D)).tolist())
            it=iter(nearest)
            for label,name in held:
                programs[label][name]=[t[1]+[next(it)] for t in allparts[label,name]]
                assert programs[label][name],(label,name)
            freq=Counter(j%128 for j in nearest)
            stats[group]=dict(train=len(base),held=len(data),views=len(held),used=len(freq),
                median_mse=round(float(np.median(err)),6))
            print(group,stats[group],flush=True)
        save(z,'programs.json',json.dumps(programs,separators=(',',':')).encode())
        save(z,'families.json',json.dumps({l:r['group'] for l,r in info.items()}).encode())
    Path('learning.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':
    if '--reuse' not in sys.argv:collect()
    train()
