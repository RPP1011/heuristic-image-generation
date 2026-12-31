"""Cross-check generated masks against benchmark hashes and measure interaction geometry."""
from pathlib import Path
from plan import read,save,sha
from grip import Grip,points,predict,METHODS
from gesture import prop_layer,figure
from report import interval
import numpy as np,cv2 as cv,copy,sys

def project(lib,q):
    _,m,x,y=prop_layer(lib,q)
    a=np.zeros((1024,1024),bool)
    h,w=m.shape
    l=max(0,x);t=max(0,y);r=min(x+w,1024);b=min(y+h,1024)
    if l<r and t<b:a[t:b,l:r]=m[t-y:b-y,l-x:r-x]>.5
    return a,int((m>.5).sum())

def generate():
    e=Grip('joint')
    plans={m:read('natural_'+m) for m in METHODS}
    rows={}
    for p in read('natural'):
        c=p['pair'][1]
        for j,seed in enumerate(p['seeds']):
            k=f"{p['index']:02d}-{j}"
            base=e.plan(p['text'],seed)
            actors=[i for i,q in enumerate(base['layers']) if 'figure' in q]
            props=[i for i,q in enumerate(base['layers']) if q['kind']==c]
            for m in METHODS:
                row=rows[m+'/'+k]={}
                record=plans[m][k]
                order=record['grip']
                row['applied']=order['role'] if order else None
                row['targeted']=bool(order and order['object'] in props)
                if len(actors)!=1 or len(props)!=1:continue
                ai=actors[0];pi=props[0]
                layers=copy.deepcopy(base['layers'])
                masks={}
                for i,(q,v) in enumerate(zip(layers,record['layers'])):
                    q.update(v)
                    if i!=ai:
                        masks[i]=project(e.lib,q)
                        assert q['alpha71']==v['alpha']
                r=layers[ai]['figure']
                mask,n=masks[pi]
                if not mask.any():continue
                # Reproduce depth ordering from gesture.draw for one actor.
                stack=[i for i in masks if layers[i]['extent']>=.32]+[ai]+[i for i in masks if layers[i]['extent']<.32]
                visible=mask.copy()
                for i in stack[stack.index(pi)+1:]:
                    if i==ai:
                        blank=np.zeros((1024,1024,3),'uint8');figure(blank,r)
                        visible[blank.max(2)>5]=False
                    else:visible[masks[i][0]]=False
                pt=points(r);vs,us=np.where(mask)
                for name,xy in pt.items():
                    gap=min(np.sqrt(((us-u)**2+(vs-v)**2).min()) for u,v in xy)
                    row[name]=round(float(gap),4)
                row.update(visible=round(float(visible.sum()/n),6),scale=r['scale'],prop=pi,actor=ai)
        if p['index']%12==0:print(p['index'],flush=True)
    save('contacts',rows)

def report():
    data=read('contacts')
    ps=read('natural')
    keys=[f"{r['index']:02d}-{j}" for r in ps for j in (0,1)]
    labels=[r['evidence']['role'] for r in ps for _ in range(2)]
    ids=np.array([int(k[:2]) for k in keys])
    out={};values={}
    for m in METHODS:
        rows=[data[m+'/'+k] for k in keys]
        v=values[m]={}
        v['touch']=np.array([int(a.get(t,1e4)<=2) for t,a in zip(labels,rows)])
        v['near']=np.array([int(a.get(t,1e4)<=.29*a.get('scale',0)) for t,a in zip(labels,rows)])
        v['visible_touch']=np.array([int(x and a.get('visible',0)>=.5) for a,x in zip(rows,v['touch'])])
        out[m]=dict(eligible=sum('scale' in a for a in rows),active=sum(bool(a['applied']) for a in rows),
          targeted=sum(a['targeted'] for a in rows),median_visible=round(float(np.median([a['visible'] for a in rows if 'visible' in a])),5),
          hand=int(v['touch'][:48].sum()),lower=int(v['touch'][48:].sum()),**{f:int(a.sum()) for f,a in v.items()})
    paired={}
    for m,b in [('transfer','wrist'),('transfer','opposite'),('transfer','joint'),('grip','transfer'),('grip','joint'),('framed','grip')]:
        paired[m+'_minus_'+b]={f:interval(v-values[b][f],ids,True,24) for f,v in values[m].items()}
    model={}
    for m in ['transfer','grip']:
        v=[predict(p['text'],p['pair'][1],m=='grip') for p in ps]
        h=[a['role']==p['evidence']['role'] for a,p in zip(v,ps)]
        model[m]=dict(correct=sum(h),hand=sum(h[:24]),lower=sum(h[24:]),prediction=[a['role'] for a in v],removed=[a['removed'] for a in v])
    save('contact_summary',dict(programs=out,deltas=paired,predictor=model))
    print(out,flush=True)

if __name__=='__main__':
    if '--report' not in sys.argv:generate()
    report()
