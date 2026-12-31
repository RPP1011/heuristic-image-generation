"""Measure estimated background material composition on validation annotations and local source reuse."""
import hashlib,zipfile,sys,json
from collections import Counter
from pathlib import Path
from plan import read,save
from report import interval
import numpy as np
import cv2 as cv

def run():
    from atmosphere import synthesize
    with zipfile.ZipFile('pan.zip') as z:
        ann=json.load(z.open('annotations/panoptic_val2017.json'))
    names={q['id']:q['name'] for q in ann['categories'] if not q['isthing']}
    val={}
    for q in ann['annotations']:
        amounts=Counter()
        for s in q['segments_info']:
            if s['category_id'] in names:amounts[names[s['category_id']]]+=s['area']
        val[q['image_id']]=dict(amounts)
    def contrast(z):
        v=cv.cvtColor(z,cv.COLOR_BGR2GRAY).reshape(15,16,15,16).transpose(0,2,1,3).reshape(225,-1)
        return v-v.mean(1,keepdims=True)
    rows=[]
    for g in ('fresh','natural'):
        ps=read('natural' if g=='natural' else 'holdout')
        for k,p in sorted(read(g+'_stage').items()):
            v=p['backdrop'];r=ps[int(k[:2])]
            out,layers,gap,coarse,stats=synthesize(p,True)
            assert stats==v['stats']
            x=contrast(out);y=np.stack([contrast(z) for z in layers])
            use=x.std(1)>=5
            corr=(x*y).sum(2)/np.maximum(.001,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=2))
            best=corr.max(0)[use]
            row=dict(key=k,group=g,patches=len(best),similar=int((best>=.95).sum()),
                     close=int((best>=.995).sum()),dominant=float(np.max(coarse.mean((1,2)))),
                     extrapolated=stats['extrapolated'])
            if 'image' in r:
                row['prior']=r.get('prior_image',False)
                row['truth']=val.get(r['image'],{})
            rows.append(row)
    save('context_rows',rows)

def dist(x):
    return {k:v/sum(x.values()) for k,v in x.items() if v>0}
def estimate(p):
    v=p['backdrop']
    est=Counter()
    for s,a in zip(v['sources'],v['stats']['shares']):
        for k,w in dist(s['area']).items():est[k]+=w*a
    return dist(est)
def report():
    rows=read('context_rows');d=Counter()
    logs={(g,m):read(g+'_'+m) for g in ('fresh','natural') for m in ('shuffled','stage')}
    a=[];ids=[];fresh=[];counts=Counter()
    for r in rows:
        g=r['group'];k=r['key']
        v=logs[g,'stage'][k]['backdrop']
        d.update(s['id'] for s in v['sources'])
        counts[g]+=int('placement' in v)
        if not r.get('truth'):continue
        actual=dist(r['truth'])
        def overlap(m):
            y=estimate(logs[g,m][k])
            return sum(min(t,y.get(c,0)) for c,t in actual.items())
        a.append([overlap('shuffled'),overlap('stage')])
        ids.append(int(k[:2])+(96 if g=='natural' else 0))
        fresh.append(not r['prior'])
    out={}
    for label,mask in [('all',np.ones(len(a),bool)),('unseen',np.array(fresh))]:
        x=np.array(a)[mask];t=np.array(ids)[mask]
        out[label]=dict(images=len(set(t)),shuffled=round(float(x[:,0].mean()),5),matched=round(float(x[:,1].mean()),5),
             delta=interval(x[:,1]-x[:,0],t))
    n=sum(q['patches'] for q in rows)
    out.update(scenes=len(rows),sources=len(d),uses=sum(d.values()),common=d.most_common(5),
        patches=n,correlation95=round(sum(r['similar'] for r in rows)/n,6),correlation995=round(sum(r['close'] for r in rows)/n,6),
        dominant=round(float(np.mean([r['dominant'] for r in rows])),5),
        extrapolated=round(float(np.mean([r['extrapolated'] for r in rows])),5),placement=counts)
    save('context_test',out);print(out)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
