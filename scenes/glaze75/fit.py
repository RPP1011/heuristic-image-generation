"""Transfer local shading from unrelated object families. Train on paired flat and color drawings."""
from shader import *
import json,zipfile,io,resvg_py
from sklearn.ensemble import ExtraTreesRegressor

GROUPS=['Objects','Travel & Places','Animals & Nature','Food & Drink','Activities']
def image(z,k):
    png=resvg_py.svg_to_bytes(svg_string=z.read(k).decode(),width=N,height=N)
    im=cv.imdecode(np.frombuffer(png,np.uint8),-1)
    if im.ndim==2:im=cv.cvtColor(im,cv.COLOR_GRAY2BGRA)
    if im.shape[2]==3:im=cv.cvtColor(im,cv.COLOR_BGR2BGRA)
    if im.shape[:2]!=(N,N):im=cv.resize(im,(N,N))
    assert im.shape==(N,N,4)
    return im

def save(z,name,data):
    z.writestr(zipfile.ZipInfo(name),data,compress_type=zipfile.ZIP_DEFLATED)
def flatten(r):
    t=r.tree_
    return np.column_stack((t.children_left,t.children_right,t.feature,t.threshold,
                            t.value.reshape(-1,3))).astype('f')
def train():
    raw=zipfile.ZipFile('fluent.zip')
    assert raw.comment==b'1ffb34c752ecf5d402f04cfb4b392c77f57c54bc'
    pre=raw.namelist()[0]
    lic=raw.read(pre+'LICENSE')
    Path('FLUENT-LICENSE.txt').write_bytes(lic)
    entries={};sample=[];valid=[];rng=np.random.default_rng(75112)
    z=zipfile.ZipFile('materials.zip','w')
    save(z,'LICENSE',lic)
    styles={}
    for file in sorted(raw.namelist()):
        if file.endswith('.svg'):
            root,style,_=file.rsplit('/',2)
            styles.setdefault((root,style),[]).append(file)
    for k in sorted(raw.namelist()):
        if not k.endswith('/metadata.json'):continue
        meta=json.loads(raw.read(k));group=meta['group']
        if group not in GROUPS:continue
        root=k.rsplit('/',1)[0]
        flat=styles.get((root,'Flat'),[])
        color=styles.get((root,'Color'),[])
        if len(flat)!=1 or len(color)!=1:continue
        x=image(raw,flat[0]);y=image(raw,color[0])
        mask=(x[:,:,3]>=245)&(y[:,:,3]>=245)
        if mask.sum()<200:continue
        label=meta['cldr'].lower()
        if label in entries:raise ValueError(label)
        # Identical geometry is not guaranteed. Learn robustly across families.
        idx=rng.choice(np.flatnonzero(mask),384,replace=True)
        inputs=features(x).reshape(-1,len(NAMES))[idx]
        delta=(y[:,:,:3].astype('f')-x[:,:,:3]).reshape(-1,3)[idx]
        token=str(len(entries))
        entries[label]=dict(id=token,group=group,words=meta['keywords'],source=root[len(pre):])
        save(z,token+'.png',cv.imencode('.png',x,[cv.IMWRITE_PNG_COMPRESSION,9])[1].tobytes())
        sample.append((group,inputs,delta))
        if len(entries)%200==0:print(len(entries),flush=True)
    save(z,'index.json',json.dumps(entries,sort_keys=True).encode())
    report={}
    for i,g in enumerate(GROUPS):
        def subset(test):
            return [np.concatenate([r[j] for r in sample if (r[0]==g)==test]) for j in [1,2]]
        X,y=subset(False);xt,yt=subset(True)
        mod=ExtraTreesRegressor(n_estimators=10,max_depth=10,min_samples_leaf=50,
            random_state=7551+i,max_features=.7,n_jobs=4)
        mod.fit(X,np.clip(y,-64,64))
        trees=[flatten(t) for t in mod.estimators_]
        for j,t in enumerate(trees):
            b=io.BytesIO();np.save(b,t,allow_pickle=False)
            save(z,str(i)+'-'+str(j)+'.npy',b.getvalue())
        pred=predict(xt,trees)
        rgb=ExtraTreesRegressor(n_estimators=10,max_depth=10,min_samples_leaf=50,
            random_state=7551+i,max_features=.7,n_jobs=4)
        rgb.fit(X[:,2:6],np.clip(y,-64,64))
        pigment=predict(xt[:,2:6],[flatten(t) for t in rgb.estimators_])
        base=lambda d:float(np.mean(np.abs(d)))
        report[g]=dict(train=len(X)//384,test=len(xt)//384,flat=base(yt),
            bias=base(yt-np.median(y,0)),pigment=base(yt-pigment),fitted=base(yt-pred),
            features=dict(zip(NAMES,mod.feature_importances_.round(5).tolist())))
        print(g,report[g],flush=True)
    save(z,'groups.json',json.dumps(GROUPS).encode())
    z.close()
    Path('fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FIT',len(entries))
if __name__=='__main__':train()
