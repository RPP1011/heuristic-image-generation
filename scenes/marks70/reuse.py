"""How much can a source be recovered from each canonical surface before staging?"""
from marks import *
from plan import read,save
from parts import artwork
import json,sys
from pathlib import Path

def descriptor(x):
    v=cv.resize(cv.cvtColor(x,cv.COLOR_BGR2GRAY),(24,24),interpolation=cv.INTER_AREA).ravel()
    v-=v.mean()
    return v/max(.0001,np.linalg.norm(v))

def band(x):
    v=cv.cvtColor(x,cv.COLOR_BGR2GRAY)
    return v-cv.GaussianBlur(v,(0,0),1.4)
def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    return float(a@b/max(.0001,np.linalg.norm(a)*np.linalg.norm(b)))

def measure():
    model=Marks('sample');lib=model.lib
    ids=sorted({int(i) for views in lib.db.values() for v in views for i in v['samples']})
    matrix=np.stack([descriptor(extend(photo(photograph(i)),paths(lib.get(i)['outline'])>0)) for i in ids])
    out={}
    print('CANDIDATES',len(ids),flush=True)
    for g in ['natural','fresh']:
        plans=read(g+'_sample')
        for v in read('natural' if g=='natural' else 'holdout'):
            for j,seed in enumerate(v['seeds']):
                k=f"{v['index']:02d}-{j}"
                p=model.plan(v['text'],seed)
                for i,q in enumerate(p['layers']):
                    if 'figure' in q:continue
                    assert q['donors']==plans[k]['layers'][i]['donors']
                    key=q['donors'][1]
                    rec=out[g+'/'+k+'/'+str(i)]=dict(key=key,kind=q['kind'],scores={})
                    src=photo(photograph(key))
                    m=paths(lib.get(key)['outline'])>0
                    valid=cv.erode(m.astype('uint8'),np.ones((5,5),'uint8'))>0
                    if valid.sum()<64:valid=m
                    gray=band(src)[valid]
                    spec=q['marks']
                    real=model.fitted.read(str(key)+'.bin')[720:]
                    rec['same_fine']=int((unpack(spec['levels'][1]['codes']).reshape(-1,2)==np.frombuffer(real,np.uint8).reshape(-1,2)).all(1).sum())
                    images={'vista':artwork(lib,key,q['ink']),'sample':decode(lib,q),'photo':src}
                    spec['levels'][1]['codes']=b64(real)
                    images['marks']=decode(lib,q)
                    spec['shuffle']=True
                    images['shuffle']=decode(lib,q)
                    del spec['levels']
                    images['wash']=decode(lib,q)
                    r=matrix@np.stack([descriptor(extend(np.clip(a,0,255),m)) for a in images.values()]).T
                    for col,(name,a) in enumerate(images.items()):
                        x=np.clip(a,0,255)
                        rec['scores'][name]=dict(source=int(ids[np.argmax(r[:,col])]),
                            corr=round(corr(band(x)[valid],gray),5),
                            rmse=round(float(np.sqrt(np.mean((x[valid]-src[valid])**2))),4))
        print('DONE',g,len(out),flush=True)
    save('reuse_rows',out)

def report():
    rows=list(read('reuse_rows').values())
    summary={}
    for m in METHODS:
        vs=[r['scores'][m] for r in rows]
        summary[m]=dict(top1=sum(v['source']==r['key'] for v,r in zip(vs,rows)),
            median_corr=round(float(np.median([v['corr'] for v in vs])),5),
            median_rmse=round(float(np.median([v['rmse'] for v in vs])),4))
    save('reuse',dict(n=len(rows),donors=len({v['key'] for v in rows}),methods=summary,
         identical_fine_grids=sum(v['same_fine']==576 for v in rows)))
    print(summary)
if __name__=='__main__':
    if '--report' not in sys.argv:measure()
    report()
