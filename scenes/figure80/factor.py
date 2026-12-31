"""Exploratory factorial control. Apply either lighting treatment to Rig alone."""
from pathlib import Path
from plan import read,save,sha
from stream import encode
import sys,json
import tailor
import numpy as np
from report import interval
from keypoints import cases

def render(style):
    assert style in ['sculpt','atelier']
    m='bare_'+style
    original=tailor.shape
    # Keep the original signed distance field and depth map from the geometric rig.
    # Only the finishing pass sees the new style flag.
    tailor.shape=lambda xy,r,method,n=tailor.SIZE:original(xy,r,'rig',n)
    e=tailor.Tailor('rig')
    for g in ['fresh','natural']:
        folder=Path('factor',g,m)
        folder.mkdir(exist_ok=True,parents=True)
        plans=read(g+'_rig')
        ps=read('holdout' if g=='fresh' else g)
        hashes={}
        for k,v in plans.items():
            if not any('figure' in a for a in v['layers']):continue
            p=e.plan(ps[int(k[:2])]['text'],v['seed'])
            for l,record in zip(p['layers'],v['layers']):
                if 'figure' in l:
                    assert l['figure']==record['figure']
                    l['figure']['style80']=style
            b=encode(e.render(p))
            (folder/(k+'.png')).write_bytes(b)
            hashes[k]=[sha(b),0]
        save('factor/'+g+'_'+m,hashes)
        print(g,m,len(hashes),flush=True)
def setup():
    for g in ['fresh','natural']:
        h={m:read('factor/'+g+'_'+m) for m in ['bare_sculpt','bare_atelier']}
        save('factor/'+g+'_hashes',h)
        for k in ('holdout','fresh_targets','natural',g+'_context'):
            p=Path('factor',k+'.json')
            if not p.exists():p.symlink_to('../'+p.name)
def archive():
    import zipfile
    with zipfile.ZipFile('factor.zip','w') as z:
        for f in ['keypoint_rows']+[g+'_'+k for g in ['fresh','natural'] for k in ['hashes','boxes','scores']]:
            name='factor/'+f+'.json'
            z.writestr(zipfile.ZipInfo(name),Path(name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)

def analyze():
    out={}
    styles=['rig','blend','bare_sculpt','sculpt','bare_atelier','atelier']
    contrasts=[('bare_sculpt','rig'),('sculpt','blend'),('bare_atelier','rig'),('atelier','blend'),
               ('blend','rig'),('sculpt','bare_sculpt'),('atelier','bare_atelier')]
    kp={**read('keypoint_rows'),**read('factor/keypoint_rows')}
    def summary(x,ids):
        y={m:np.array(v,dtype=float) for m,v in x.items()}
        return dict(n=len(ids),mean={m:round(float(v.mean()),6) for m,v in y.items()},
            paired={a+'_minus_'+b:interval(y[a]-y[b],ids) for a,b in contrasts})
    x={m:[] for m in styles};ids=[]
    for g,k,xy in cases():
        ids.append(int(k[:2])+(96 if g=='natural' else 0))
        for m in styles:
            score,pred=kp['/'.join((g,m,k))]
            p=np.array(pred)
            def hit(p):return (np.linalg.norm(xy-p,axis=1)<=np.ptp(xy,axis=0).max()*.1).mean()
            x[m].append(max(hit(p),hit(p[[0,2,1,4,3,6,5,8,7,10,9,12,11]])) if score>=.5 else 0)
    out['pck']=summary(x,ids)
    for g in ['fresh','natural']:
        h=read('factor/'+g+'_hashes')
        keys=sorted(h['bare_atelier'])
        assert keys==sorted(h['bare_sculpt'])==sorted(k for k,r in read(g+'_rig').items() if any('figure' in a for a in r['layers']))
        s={(r['method'],r['key']):r for r in read(g+'_scores')+read('factor/'+g+'_scores')}
        result=out[g]={}
        for metric in ('rank','aesthetic','align'):
            def value(v):return int(v==1) if metric=='rank' else v
            result[metric]=summary({m:[value(s[m,k][metric]) for k in keys] for m in styles},[int(k[:2]) for k in keys])
        boxes={**read(g+'_boxes'),**read('factor/'+g+'_boxes')}
        for metric in ['all','person']:
            ks=[k for k in keys if 'rig/'+k in boxes and (metric=='all' or 'person' in boxes['rig/'+k])]
            def detected(b):return b['person'][0]>=.5 if metric=='person' else min(v[0] for v in b.values())>=.5
            result[metric]=summary({m:[detected(boxes[m+'/'+k]) for k in ks] for m in styles},[int(k[:2]) for k in ks])
    print(out['pck']['mean'],out['natural']['person']['mean'])
    save('factor_results',out)
if __name__=='__main__':
    if sys.argv[1]=='render':render(sys.argv[2])
    elif sys.argv[1]=='setup':setup()
    elif sys.argv[1]=='archive':archive()
    elif sys.argv[1]=='report':analyze()
    else:raise ValueError(sys.argv)
