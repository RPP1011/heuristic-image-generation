"""Evaluate text edits against independent detections and pixel changes on both objects."""
from plan import read,save,sha
from manifest import METHODS,geometry
from report import interval
from pathlib import Path
import sys,cv2 as cv,numpy as np
cv.setNumThreads(1)
HUES=dict(red=0,yellow=60,green=120,blue=240,purple=285)
def region(box):
    x,y,a,b=box
    dx=(a-x)*.18;dy=(b-y)*.18
    return np.s_[round(y+dy):round(b-dy),round(x+dx):round(a-dx)]
def color(pic,box):
    crop=pic[region(box)]
    if not crop.size:return {}
    h,s,v=cv.split(cv.cvtColor(crop,cv.COLOR_BGR2HSV))
    mask=(s>=76)&(v>=60)
    hits={}
    for k,angle in HUES.items():
        diff=abs((h.astype('f')*2-angle+180)%360-180)
        hits[k]=round(float(np.mean((diff<=26)&mask)),6)
    return hits
def predicted(hist):
    return max(hist,key=hist.get) if hist and max(hist.values())>=.12 else None
def protocol(g):
    out=[]
    ps=read(g);hh=read(g+'_hashes')
    ss={(v['method'],v['key']):v for v in read(g+'_scores')}
    controlled=g=='confirm'
    box=read('confirm_boxes') if controlled else {}
    step=3 if controlled else 2
    for method in METHODS:
        plans=read(g+'_'+method) if method!='reference' else None
        for i in range(0,len(ps),step):
            p=ps[i]
            assert all(s['seeds']==p['seeds'] for s in ps[i:i+step])
            for j in range(2):
                ks=[f'{i+z:02d}-{j}' for z in range(step)]
                scores=[ss[method,k] for k in ks]
                hs=[hh[method][k][0] for k in ks]
                assert hs==[v['sha'] for v in scores]
                if controlled:
                    a,b,c=[v['contrast'] for v in scores]
                    margin=a[0]+c[2]-a[2]-c[0]
                else:margin=sum(v['contrast'] for v in scores)
                row=dict(method=method,id=i//step,seed=j,group=p['group'],changed=hs[0]!=hs[-1],margin=margin,
                    align=float(np.mean([v['align'] for v in scores])),aesthetic=float(np.mean([v['aesthetic'] for v in scores])))
                if plans:
                    t=plans[ks[0]]
                    row['stable']=all(geometry(t)==geometry(plans[k]) for k in ks[1:])
                    row['layers']=len(t['layers'])
                    row['bound']=sum(bool(l.get('surface',{}).get('hue') or l.get('surface',{}).get('material')) for l in t['layers'])
                if controlled:
                    det=[];images=[]
                    for z,k in enumerate(ks):
                        b=Path(g,method,k+'.png').read_bytes();assert sha(b)==hs[z]
                        img=cv.imdecode(np.frombuffer(b,np.uint8),1)
                        images.append(img)
                        d=[]
                        for cls,expected in zip(p['pair'],ps[i+z]['colors']):
                            conf,coords=box[method+'/'+k][cls]
                            hist=color(img,coords) if conf>=.5 else {}
                            d.append(dict(cls=cls,expected=expected,detected=conf>=.5,match=predicted(hist)==expected,
                                hist=hist,box=coords if conf>=.5 else []))
                        det.append(d)
                    row.update(det=det,one_changed=hs[0]!=hs[1])
                    delta=cv.absdiff(images[0],images[1]).mean(2)
                    row['fraction']=round(float((delta>5).mean()),6)
                    # Evaluate both methods in the first frame's coordinates, with no access to renderer masks.
                    for slot,name in enumerate(['target','other']):
                        rect=det[0][slot]['box']
                        if rect:
                            patch=delta[region(rect)]
                            if patch.size:row[name]=round(float(patch.mean()),6)
                out.append(row)
    return out
def report():
    rows=read('intervention_rows');out={}
    for label in ['color','texture','both','controlled']:
        sets=out[label]={};v={}
        for m in METHODS:
            part=[r for r in rows if r['method']==m and (r['group']==label or label=='both' and r['group']!='controlled')]
            n=len(part);ids=np.array([r['id'] for r in part])
            diff=np.array([r['margin'] for r in part])
            stats=v[m]=dict(assignment=(diff>1e-6)+.5*(abs(diff)<=1e-6))
            s=sets[m]=dict(n=n,wins=int((diff>1e-6).sum()),ties=int((abs(diff)<=1e-6).sum()),changed=sum(r['changed'] for r in part),
                assignment=float(stats['assignment'].mean()),align=float(np.mean([r['align'] for r in part])),
                aesthetic=float(np.mean([r['aesthetic'] for r in part])))
            if m!='reference':
                s.update(stable=sum(r['stable'] for r in part),two=sum(r['layers']==2 for r in part),both_bound=sum(r['bound']==2 for r in part))
            if label=='controlled':
                trials=[d for r in part for d in r['det']]
                success=[all(e['match'] for e in d) for d in trials]
                s.update(images=len(trials),both=sum(all(e['detected'] for e in d) for d in trials),both_color=sum(success),
                    each_color=sum(e['match'] for d in trials for e in d),
                    edit_changed=sum(r['one_changed'] for r in part),mean_fraction=float(np.mean([r['fraction'] for r in part])))
                stats['color']=np.array(success,dtype='f').reshape(-1,3).mean(1)
                for name in ['target','other']:
                    vals=[r[name] for r in part if name in r]
                    s[name]=[len(vals),float(np.mean(vals)) if vals else None]
                stats['local']=np.array([float(r.get('target',0)>=10 and r.get('other',255)<=3) for r in part])
                s['local']=int(stats['local'].sum())
                s['possible']=sum('target' in r and 'other' in r for r in part)
                s['retained']=sum(all(x['match'] for d in r['det'][:2] for x in d) for r in part)
        for a,b in [('pigment','infill'),('pigment','fixed'),('pigment','neutral'),('pigment','reverse'),('pigment','reference'),('relief','pigment')]:
            sets[a+'_minus_'+b]={name:interval(x-v[b][name],ids) for name,x in v[a].items()}
        print(label,[(m,sets[m]['changed'],sets[m]['assignment'],sets[m].get('both_color')) for m in METHODS])
    save('interventions',out)
if __name__=='__main__':
    if '--report' not in sys.argv:save('intervention_rows',protocol('focus')+protocol('confirm'))
    report()
