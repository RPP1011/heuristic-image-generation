"""One unseen photograph per seven-source view. Is the fitted support predictive?"""
from fit import fit,small
from weave import unpack,warp,solve,raw,paths,extend,FULL
from parts import Bank
from pathlib import Path
import cv2 as cv,numpy as np,json,sys
def run():
    lib=Bank()
    rows=[]
    rng=np.random.default_rng(771390)
    def iou(a,b):return float((a&b).sum()/max(1,(a|b).sum()))
    for name,vv in sorted(lib.db.items()):
        for j,v in enumerate(vv):
            examples=v['samples']
            if len(examples)!=7:continue
            hold=sorted(examples,key=int)[rng.integers(7)]
            train={'samples':{k:a for k,a in examples.items() if k!=hold}}
            buf,n=fit(lib,train)
            h,d,r=unpack(buf)
            assert n==6 and examples[hold]['image'] not in h['images'] and int(hold) not in h['ids']
            def mask(z):return cv.resize(z,(192,192),interpolation=cv.INTER_CUBIC)>0
            base=mask(d[0])
            if base.sum()<100:
                k=h['fallback']
                base=paths(lib.get(h['ids'][k])['outline'])>0
                if h['flip'][k]:base=base[:,::-1].copy()
            actual=paths(lib.get(int(hold))['outline'])>0
            flip=iou(base,actual[:,::-1])>iou(base,actual)
            if flip:actual=actual[:,::-1].copy()
            def align(k,m,rev):
                im=raw(lib,k)
                if rev:im=im[:,::-1].copy()
                return warp(extend(im,m),FULL+.92*solve(base,m))
            target=align(int(hold),actual,flip)
            samples=[];overlap=[]
            for k,rev in zip(h['ids'],h['flip']):
                m=paths(lib.get(k)['outline'])>0
                if rev:m=m[:,::-1].copy()
                samples.append(align(k,m,rev))
                overlap.append(iou(m,actual))
            def block(t):
                y=cv.cvtColor(t,cv.COLOR_BGR2YCrCb)
                y[:,:,0]-=np.median(y[base])
                return small(y,16)
            # Compare local low-frequency texture after removing one luminance offset.
            truth=block(target)
            err=np.stack([np.abs(block(s)-truth).mean(2) for s in samples])
            weights=small(base.astype('f'),16)
            def loss(a):return round(float((a*weights).sum()/weights.sum()),5)
            def select(score):return np.take_along_axis(err,score.argmax(0)[None],axis=0)[0]
            global_index=int((r*weights).sum((1,2)).argmax())
            axes=[iou(mask(d[0]+x*d[1]+y*d[2]),actual) for x in (-1.,0.,1.) for y in (-1.,0.,1.)]
            rows.append(dict(name=name,view=j,excluded=int(hold),images=h['images'],test_image=examples[hold]['image'],
                  mean_iou=round(iou(base,actual),6),single_iou=round(float(np.mean(overlap)),6),
                  medoid_iou=round(overlap[h['fallback']],6),best_fit=round(max(axes),6),
                  random=loss(err.mean(0)),local=loss(select(r)),global_best=loss(err[global_index]),
                  oracle=loss(err.min(0)),average_pixels=loss(abs(np.mean([block(s) for s in samples],0)-truth).mean(2))))
            if len(rows)%60==0:print('HELD',len(rows),flush=True)
    Path('held_rows.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
def report():
    rows=json.loads(Path('held_rows.json').read_text());names=sorted({r['name'] for r in rows})
    assert all(r['test_image'] not in r['images'] for r in rows)
    rng=np.random.default_rng(77050)
    cat=np.array([names.index(r['name']) for r in rows]);n=np.bincount(cat)
    ix=rng.integers(0,len(n),size=(10000,len(n)))
    values={key:np.array([r[key] for r in rows]) for key in ('mean_iou','single_iou','medoid_iou','best_fit','random','local','global_best','oracle','average_pixels')}
    stats=dict(views=len(rows),categories=len(names),means={k:round(float(v.mean()),6) for k,v in values.items()})
    for a,b in [('mean_iou','single_iou'),('mean_iou','medoid_iou'),('local','random'),('local','global_best'),('local','average_pixels')]:
        d=values[a]-values[b]
        boot=np.bincount(cat,weights=d)[ix].sum(1)/n[ix].sum(1)
        stats[a+'_minus_'+b]=np.round([d.mean(),*np.percentile(boot,[2.5,97.5])],6).tolist()
    Path('held.json').write_text(json.dumps(stats,indent=1)+'\n');print(stats)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
