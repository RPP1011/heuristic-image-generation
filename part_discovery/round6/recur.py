"""Reapply the two wheel-like appearance models from experiment five, then learn pair geometry."""
from round6.shared import *
from scipy.fft import idctn
from scipy.spatial.distance import cdist
def unit(x):
    a=x.astype('f').reshape(len(x),-1)
    a-=a.mean(1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),.01)
def contexts(split,idx):
    out=[]
    for j,x,y,s in boxes(split)[idx]:
        pic=photo(split,int(j))
        win=cv2.getRectSubPix(pic,(int(s)*2,int(s)*2),(float(x)-.5,float(y)-.5))
        out.append(cv2.resize(win,(32,32),interpolation=cv2.INTER_AREA))
    return np.stack(out)
def parts(split,idx):
    w=np.load(F/'context'/'wide.npz')['weights']
    proto=idctn(w[:,0].reshape(3,44,44),s=(80,80),axes=(1,2),norm='ortho')
    proto=unit(np.stack([cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA) for a in proto]))
    q=contexts(split,idx)
    z=unit(q)
    r=z@proto.T
    # Reward the wheel-like modes from round five, discount their light-like sibling.
    return z,r[:,1:].max(1)-.45*r[:,0]+.25*assignments(split)[1][idx]
def candidates(split):
    pairs=fullpairs(split)
    ix,inv=np.unique(pairs,return_inverse=True)
    a,b=inv.reshape(-1,2).T
    z,c=parts(split,ix)
    match=(z[a]*z[b]).sum(1)
    score=.5*(c[a]+c[b])+.24*match
    xy=coordinates(split,pairs)
    # Exchangeable endpoints, measure displacement in local scales.
    d=xy[:,4:6]-xy[:,1:3]
    t=np.arctan2(d[:,1],d[:,0])
    sep=np.linalg.norm(d,axis=1)/np.sqrt(xy[:,3]*xy[:,6])
    u=np.stack([np.cos(2*t)/.5,np.sin(2*t)/.5,np.log(sep)/.33,np.abs(np.log(xy[:,3]/xy[:,6]))/.35],axis=1)
    return pairs,xy,u,score
def unique(xy,score):
    order=np.argsort(-score,kind='stable')
    return order[np.sort(np.unique(xy[order,0],return_index=True)[1])]
def density(state,u):
    d=cdist(u,state['u'],'sqeuclidean')
    return np.exp(-.5*d)@state['w']
def fit(u,xy,s):
    j=unique(xy,s)[:100]
    wt=np.exp(6*(s[j]-s[j[0]]))
    return {'u':u[j],'w':wt/wt.sum(),'idx':j}
def main():
    info={};out={}
    for split in splits:
        pairs,xy,u,s=candidates(split)
        if split=='train':
            state=fit(u,xy,s)
            np.savez(R/'geometry.npz',**state)
        g=density(state,u)
        joint=s+.12*np.log(.003+g)
        a=unique(xy,joint);b=unique(xy,s)
        out[split]=xy[a];out[split+'_appearance']=xy[b]
        out[split+'_indices']=pairs[a];out[split+'_score']=joint[a]
        info[split]=dict(photos=len(a),pairs=len(s),top_scores=joint[a[:25]].tolist())
        print(split,len(a),joint[a[:6]],xy[a[:3]],flush=True)
        if split=='train':
            for k,q in [('joint',a),('appearance',b)]:
                pics=[render_pair(photo(split,p[0]),p,128) for p in xy[q[:48]]]
                cv2.imwrite(str(R/'work'/(k+'.png')),np.vstack([np.hstack(pics[t:t+8]) for t in range(0,48,8)]))
    np.savez(R/'recurrence.npz',**out)
    (R/'coverage.json').write_text(json.dumps(info,indent=1))
if __name__=='__main__':main()
