"""Convert text and skeletons in the training atlas to inspectable pose histograms."""
from pathlib import Path
import numpy as np,json,zipfile
from collections import Counter
from functools import lru_cache

def descriptors(x):
    x=np.asarray(x,dtype=float)
    # All coordinates relative to the pelvis, in torso lengths.
    knee=x[...,9:11,:];foot=x[...,11:13,:];hip=x[...,7:9,:]
    wrist=x[...,5:7,:];head=x[...,0,:]
    a=knee-hip;b=foot-knee
    dot=(a*b).sum(-1)/np.maximum(.001,np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    return np.stack([foot[...,1].mean(-1),knee[...,1].mean(-1),dot.mean(-1),
        abs(foot[...,0,0]-foot[...,1,0]),abs(head[...,0]),head[...,1],
        wrist[...,1].min(-1),wrist[...,1].max(-1),np.abs(wrist[...,0]).max(-1),
        abs(wrist[...,0,0]-wrist[...,1,0]),abs(foot[...,0,1]-foot[...,1,1])],axis=-1)
NAMES=['ankle_drop','knee_drop','knee_extension','stride','lean','nose_height',
       'upper_hand','lower_hand','reach','hand_span','step_height']
def quantize(d,cuts):
    return (d[...,None]>cuts).sum(-1)
def train():
    with zipfile.ZipFile('poses.zip') as z:poses=json.loads(z.read('atlas.json'))['poses']
    n=len(poses)
    d=descriptors([p[2] for p in poses])
    cuts=np.quantile(d,np.arange(1,10)*.1,axis=0).T
    x=quantize(d,cuts)
    counts=Counter(t for p in poses for t in p[3] if ' ' not in t)
    words=sorted(t for t,n in counts.items() if n>=20)
    index={w:i for i,w in enumerate(words)}
    h=np.zeros((len(words),len(NAMES),10))
    total=np.zeros(len(words))
    for i,(_,_,_,tokens,_) in enumerate(poses):
        for t,k in tokens.items():
            if t in index:
                j=index[t];w=min(k,4)
                h[j,np.arange(len(NAMES)),x[i]]+=w
                total[j]+=w
    base=np.array([np.bincount(c,minlength=10) for c in x.T])/n
    likelihood=(h+22*base)/(total[:,None,None]+22)
    ratio=np.log(likelihood/base)
    info=(likelihood*ratio).sum(-1)
    # Discount low sample counts. Save the per-feature log density ratio.
    coef=ratio*np.sqrt(info[:,:,None]/(.03+info[:,:,None]))
    table={}
    for i,t in enumerate(words):
        j=int(np.argmax(info[i]))
        table[t]=dict(n=counts[t],feature=NAMES[j],information=round(float(info[i,j]),5),
            distribution=likelihood[i,j].round(4).tolist())
    Path('lexicon.json').write_text(json.dumps(table,sort_keys=True,separators=(',',':'))+'\n')
    np.savez_compressed('verbs.npz',words=words,cuts=cuts,coef=coef.astype('f'),bins=x.astype('uint8'))
    print(n,len(words),Path('verbs.npz').stat().st_size)
    for t in ['sitting','standing','riding','jumping','throwing','surfing','swinging','holding']:print(t,table.get(t))
if __name__=='__main__':train()
