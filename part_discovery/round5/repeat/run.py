"""Mine repeated parts within a frame and generalize across frames."""
from round5.shared import *
out=root/'repeat'
def norm(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-6)
def desc(imgs):
    y=np.empty((len(imgs),320),'f')
    for j in range(0,len(y),768):
        v=imgs[j:j+768].astype('f')
        m=v.reshape(len(v),8,5,8,5).mean((2,4))
        l=(m-m.mean((1,2),keepdims=True)).reshape(len(v),-1)
        dx=np.roll(v,-1,2)-np.roll(v,1,2)
        dy=np.roll(v,-1,1)-np.roll(v,1,1)
        dx[:,:,[0,-1]]=dy[:,[0,-1],:]=0
        z=np.stack([abs(dx),abs(dy),abs(dx+dy)*.707,abs(dx-dy)*.707],-1)
        edge=np.sqrt(z.reshape(len(v),8,5,8,5,4).mean((2,4)))
        grad=edge-edge.mean((1,2),keepdims=True)
        y[j:j+len(v)]=norm(np.concatenate([norm(l),norm(grad.reshape(len(v),-1))],1))
    return y
def fit(y,boxes):
    pairs=[]
    for idx in np.split(np.arange(len(y)),np.flatnonzero(np.diff(boxes[:,0]))+1):
        if len(idx)<2:continue
        z=y[idx];sim=z@z.T
        pos=boxes[idx,1:3]
        size=boxes[idx,3]
        sep=np.abs(pos[:,None]-pos[None,:]).max(2)
        sim[sep<(size[:,None]+size[None,:])*.5]=-2
        best=sim.argmax(1)
        i=np.arange(len(idx))
        keep=(best[best]==i)&(best<i)&(sim[i,best]>.35)
        cand=i[keep];cand=cand[np.argsort(-sim[cand,best[cand]])[:18]]
        if len(cand):pairs.append(np.stack([idx[cand],idx[best[cand]]],1))
    pairs=np.vstack(pairs)
    np.savez_compressed(out/'pairs.npz',pairs=pairs)
    z=norm(y[pairs].mean(1))
    print('reciprocal training pairs',len(z),flush=True)
    rng=np.random.default_rng(201)
    c=z[rng.choice(len(z),256,replace=False)]
    for j in range(22):
        sim=z@c.T;k=sim.argmax(1)
        idx=k.argsort();keep,first=np.unique(k[idx],return_index=True)
        c[keep]=norm(np.add.reduceat(z[idx],first,axis=0))
    return dict(c=c)
def load():return dict(np.load(out/'weights.npz'))
def score(bank,y):
    ids=[];scores=[]
    for j in range(0,len(y),2048):
        sim=y[j:j+2048]@bank['c'].T
        ids.append(sim.argmax(1));scores.append(sim.max(1))
    return np.concatenate(ids),np.concatenate(scores)
def assign(bank,imgs):return score(bank,desc(imgs))
def main():
    for split in ['train','name','cars','bikes']:
        a,b=data(split);y=desc(a)
        if split=='train':np.savez(out/'weights.npz',**fit(y,b))
        ids,v=score(load(),y)
        np.savez(out/(split+'.npz'),ids=ids,scores=v)
        print(split,len(ids),flush=True)
        del a,b,y
if __name__=='__main__':main()
