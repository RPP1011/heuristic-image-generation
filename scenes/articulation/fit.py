"""Fit an empirical distribution over normalized human skeletons, one per image."""
import json
import re
from collections import defaultdict, Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sklearn.cluster import KMeans

# A caption describes an image, not necessarily its largest annotated person.
# Favor specific verbs over generic ones, and use the most frequent vote.
PATTERNS = {
    'cycle':r'(rid\w*|pedal\w*|on|sitting)\b.{0,28}\b(bicycle|bike|motorcycle|motorbike|scooter)s?|biking|cycling',
    'mount':r'(rid\w*|astride|on|sitting)\b.{0,28}\b(horse|elephant|camel|pony)s?|horseback',
    'skate':r'skateboard\w*|skating',
    'surf':r'surfing|surfer\w*|surfboard\w*',
    'ski':r'skiing|skier\w*|snowboard\w*',
    'swing':r'swing\w*|hitting|hit|hits|tennis',
    'throw':r'throw\w*|pitching|pitches|tossing',
    'jump':r'jump\w*|leap\w*',
    'run':r'run|running|runs|sprinting|jogging',
    'sit':r'sits|sitting|seated',
    'walk':r'walk\w*|stroll\w*',
    'hold':r'hold\w*|carr(y|ies|ying)|gripping',
    'stand':r'stand|stands|standing|poses|posing'
}
RULES=[(k,re.compile(r'\b(?:'+v+r')\b',re.I)) for k,v in PATTERNS.items()]

def action(c):
    return next((k for k,p in RULES if p.search(c)),None)

def extract(z,split):
    def read(name):
        with z.open('annotations/'+name+'_'+split+'2017.json') as f:
            return json.load(f)['annotations']
    captions=defaultdict(list)
    for r in read('captions'):
        captions[r['image_id']].append((r['id'],r['caption'].strip()))
    best={}
    for r in read('person_keypoints'):
        i=r['image_id']
        if i not in best or r['area']>best[i]['area']:best[i]=r
    for i,r in sorted(best.items()):
        if r['bbox'][3]<80 or r['num_keypoints']<13:continue
        pts=np.asarray(r['keypoints']).reshape(-1,3)[[0,*range(5,17)]]
        if not pts[:,2].all() or (pts[:,2]==2).sum()<10:continue
        p=pts[:,:2].astype(float)
        hip=p[7:9].mean(0)
        neck=p[1:3].mean(0)
        length=np.linalg.norm(hip-neck)
        if length<.18*r['bbox'][3] or length<17:continue
        p=(p-hip)/length
        # Mirror to favor rightward motion. Preserve anatomical labels by swapping sides.
        if p[0,0]<.5*p[1:3,0].mean():
            p[:,0]*=-1
            p[1:]=p[1:].reshape(-1,2,2)[:,::-1].reshape(-1,2)
        if np.abs(p).max()>3.2:continue
        votes=Counter(filter(None,(action(c) for _,c in sorted(captions[i]))))
        if not votes:continue
        a=votes.most_common(1)[0][0]
        cid,c=next((cid,c) for cid,c in sorted(captions[i]) if action(c)==a)
        yield i,a,p,cid,c

def fit(X):
    # Cluster in joint space. Blend an observed example towards its center
    # to retain bent limbs that would disappear in a coordinate-wise average.
    km=KMeans(n_clusters=min(8,max(1,len(X)//20)),random_state=53,n_init=8)
    labels=km.fit_predict(X.reshape(len(X),-1))
    modes=[]
    for k in range(km.n_clusters):
        group=X[labels==k]
        if len(group)<max(4,.033*len(X)):continue
        center=group.mean(0)
        nearest=group[((group-center)**2).sum((1,2)).argmin()]
        pose=.35*center+.65*nearest
        modes.append(dict(n=len(group),p=pose.round(4).tolist()))
    return dict(total=len(X),modes=sorted(modes,key=lambda m:-m['n']))

def losses(model,X):
    M=np.array([m['p'] for m in model['modes']])
    w=np.array([m['n'] for m in model['modes']])
    w=w/w.sum()
    def d(a,b):
        return np.linalg.norm(a[:,None]-b,axis=-1).mean(2)
    # Energy score for a distribution, in torso lengths. Reward calibrated spread.
    return d(X,M)@w-.5*(w@d(M,M)@w)

def main():
    with ZipFile('anno.zip') as z:
        train=list(extract(z,'train'))
        val=list(extract(z,'val'))
    assert not {r[0] for r in train}&{r[0] for r in val}
    X=lambda rows,a:np.array([p for i,k,p,*_ in rows if k==a or a=='any'])
    models={a:fit(X(train,a)) for a in ['any',*PATTERNS] if len(X(train,a))>=20}
    Path('poses.json').write_text(json.dumps(dict(patterns=PATTERNS,models=models),separators=(',',':'))+'\n')
    rows=[]
    for i,k,p,cid,c in val:
        row=dict(image=i,action=k,caption_id=cid,text=c)
        for a in ('any',k):
            row[a]=float(losses(models.get(a,models['any']),p[None])[0])
        rows.append(row)
    Path('validation.json').write_text(json.dumps(rows)+'\n')
    def report(rs):
        x=np.array([[r['any'],r[r['action']]] for r in rs])
        rng=np.random.default_rng(411)
        d=x[:,1]-x[:,0]
        return dict(n=len(x),blind=x[:,0].mean(),conditioned=x[:,1].mean(),
                    gap=d.mean(),ci=np.percentile(rng.choice(d,(5000,len(d))).mean(1),[2.5,97.5]).tolist())
    summary={a:dict(train=m['total'],modes=len(m['modes']),**report([r for r in rows if a=='any' or r['action']==a]))
             for a,m in models.items() if a=='any' or any(r['action']==a for r in rows)}
    print(json.dumps(summary,indent=2))
    Path('pose_results.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
