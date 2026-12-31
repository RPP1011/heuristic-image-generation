"""Recovery from simulated occlusion. The query photograph is entirely excluded from the shape index."""
from pathlib import Path
from plan import read,save,sha
from shape_bank import shapes,held
from paint import raw
from complete import closing,extend,vote
import numpy as np,cv2 as cv,sys

def observe(q,mode):
    assert held(q['source'])
    x,y,w,h=q['rect']
    _,lab=raw({},q['source'])
    photo=Path("photos",str(q['source'])+'.jpg').read_bytes()
    rgb=cv.imdecode(np.frombuffer(photo,np.uint8),1)[y:y+h,x:x+w]
    a=(lab[y:y+h,x:x+w]==q['region']).astype('uint8')
    # Fitting and scoring use a known tight target rectangle. No hidden pixels enter the solver.
    scale=154/max(w,h)
    size=max(8,round(w*scale)),max(8,round(h*scale))
    rgb=cv.resize(rgb,size,interpolation=cv.INTER_AREA)
    gt=cv.resize(a,size,interpolation=cv.INTER_NEAREST)>0
    h,w=gt.shape
    y,x=np.indices((h,w))
    y=(y+.5)/h;x=(x+.5)/w
    rng=np.random.default_rng(q['source']+88772)
    if mode=='band':
        u=x if w>h else y
        unknown=abs(u-rng.uniform(.32,.68))<.115
    elif mode=='edge':
        u=[x,1-x,y,1-y][int(rng.integers(4))]
        unknown=u<.26
    else:
        u=x-rng.uniform(.37,.63);v=y-rng.uniform(.36,.64)
        unknown=((u+.32*v)/.32)**2+(v/.28)**2<1
    return rgb,gt,unknown

def predict(kind,rgb,v,u,source):
    assert np.all(rgb[~v]==0) and not (v&u).any()
    neighbors=shapes().nearest(kind,v,u,{source})
    assert all(not held(t['source']) and t['source']!=source for t in neighbors)
    mask,color,texture=vote(rgb,v,u,neighbors,{})
    single=vote(rgb,v,u,neighbors[:1],{})[0]
    nearest=extend(rgb,v)
    reverse=np.where(u[:,::-1],v[::-1],v[:,::-1])
    estimates={'none':(np.zeros_like(v),nearest),'close':(closing(v),nearest),
               'mirror':(reverse,nearest),'single':(single,nearest),
               'vote':(mask,nearest),'infill':(mask,color),'weave':(mask,texture)}
    return {name:(m&u,c) for name,(m,c) in estimates.items()},neighbors

def run():
    rows=[]
    qs=read('challenge')
    for i,q in enumerate(qs):
        for mode in ('band','edge','patch'):
            rgb,gt,u=observe(q,mode)
            v=gt&~u;target=gt&u
            if min(v.sum(),target.sum())<32:continue
            estimates,neighbors=predict(q['kind'],np.where(v[:,:,None],rgb,0),v,u,q['source'])
            values={}
            for name,(m,c) in estimates.items():
                same=m&target
                delta=np.abs(rgb.astype('f')-c).mean(2)
                score=(delta[same].sum()+255*int((m^target).sum()))/int((m|target).sum())
                values[name]=dict(iou=round(float(same.sum()/(m|target).sum()),6),
                    composite=round(float(score),5),mae=round(float(delta[target].mean()),5),
                    hit=int(same.sum()),extra=int((m&~target).sum()),miss=int((target&~m).sum()))
            rows.append(dict(example=i,source=q['source'],kind=q['kind'],mask=mode,neighbors=neighbors,values=values))
        if i%50==0:print(i,len(qs),flush=True)
    save('recovery_rows',rows)
def interval(x,groups):
    rng=np.random.default_rng(88414)
    keys,idx=np.unique(groups,return_inverse=True)
    z=np.bincount(idx,weights=x);cnt=np.bincount(idx)
    rep=rng.integers(len(keys),size=(5000,len(keys)))
    dif=z[rep].sum(1)/cnt[rep].sum(1)
    return np.round([np.mean(x),*np.percentile(dif,[2.5,97.5])],6).tolist()
def report():
    rows=read('recovery_rows')
    result={}
    for label in ('all','band','edge','patch'):
        part=[r for r in rows if label=='all' or r['mask']==label]
        groups=[r['source'] for r in part]
        r=result[label]=dict(n=len(part),images=len(set(groups)),classes=len({v['kind'] for v in part}))
        metrics={}
        for name in part[0]['values']:
            values=[v['values'][name] for v in part]
            x=metrics[name]={k:np.array([v[k] for v in values]) for k in ('iou','mae','composite')}
            r[name]={k:round(float(a.mean()),6) for k,a in x.items()}
            tp,fp,fn=[sum(v[k] for v in values) for k in ('hit','extra','miss')]
            r[name].update(precision=round(tp/max(1,tp+fp),5),recall=round(tp/(tp+fn),5))
        for a,b in [('infill','close'),('infill','mirror'),('infill','single'),('infill','vote'),('weave','vote')]:
            r[a+'_minus_'+b]={k:interval(v-metrics[b][k],groups) for k,v in metrics[a].items()}
    save('recovery',result);print(result['all'])
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
