"""Local state in canonical feature coordinates. All learned parameters come from training."""
from pathlib import Path
import cv2,numpy as np,json
cv2.setNumThreads(1)
D=Path('round7')
N=48
Y,X=np.indices((N,N),dtype='f')-(N-1)/2
rad=np.maximum(abs(X),abs(Y));core=rad<12;gap=(rad>=12)&(rad<18);seen=~gap
def resized(a):return np.stack([cv2.resize(q.astype('f'),(N,N),interpolation=cv2.INTER_AREA) for q in a])
def normalize(x):
    a=x[:,seen];m=a.mean(1);s=np.maximum(a.std(1),12)
    return (x-m[:,None,None])/s[:,None,None],m,s
def feat(x):
    a=x[:,core]
    return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),8)
def solve(x,y,ridge):
    x=x.astype('d');y=y.astype('d')
    mu=x.mean(0);target=y.mean(0)
    x=x-mu
    gram=x@x.T
    dual=np.linalg.solve(gram+np.eye(len(x))*ridge*gram.trace()/len(x),y-target)
    return (x.T@dual).astype('f'),mu.astype('f'),target.astype('f')
def fit(a,y):
    z,_,_=normalize(a)
    # Regularized regression of missing pixels and an independent discriminant on the inner data.
    M,mu,c=solve(z[:,seen],z[:,gap],.22)
    w,u,b=solve(feat(a),2*y-1,.4)
    return dict(M=M,mu=mu,c=c,w=w,u=u,b=b)
def vote(s,x):return (feat(x)-s['u'])@s['w']+s['b']
def predict(s,x):
    bare=x.copy();bare[:,gap]=0
    z,m,sd=normalize(bare)
    y=((z[:,seen]-s['mu'])@s['M']+s['c'])*sd[:,None]+m[:,None]
    base=np.stack([cv2.inpaint(a,gap.astype('uint8'),3,cv2.INPAINT_NS)[gap] for a in bare])
    mean=s['c']*sd[:,None]+m[:,None]
    return base,y,mean
def train():
    from round7.data import training
    a,y,p,ix=training();a=resized(a);p=resized(p)
    pred=np.zeros(len(y));rid=np.zeros_like(a[:,gap]);base=rid.copy()
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        s=fit(a[keep],y[keep])
        pred[i]=vote(s,a[i:i+1])[0];base[i],rid[i],_=predict(s,a[i:i+1])
    delta=rid-base
    beta=np.clip((delta*(a[:,gap]-base)).sum()/np.square(delta).sum(),0,1)
    cv=dict(n=len(y),correct=int(((pred>0)==y).sum()),by_group=[float(((pred[g]>0)==y[g]).mean()) for g in [y==0,y==1]],weight=float(beta))
    print('Training leave-one-out',cv)
    s=fit(a,y)
    np.savez_compressed(D/'local.npz',**s,proto=p,beta=beta,indices=ix)
    (D/'cv.json').write_text(json.dumps(cv,indent=2))
def test():
    from round7.data import testing
    s=dict(np.load(D/'local.npz'));a,ix=testing();x=resized(a);base,rid,mean=predict(s,x)
    blind=x.copy();blind[:,gap]=199
    for v,w in zip(predict(s,blind),[base,rid,mean]):assert np.array_equal(v,w)
    report={'photos':len(x),'weight':float(s['beta'])};vals={}
    for method,y in [('mean',mean),('inpaint',base),('ridge',rid),('hybrid',base+s['beta']*(rid-base))]:
        e=y-x[:,gap];v=(e**2).mean(1)
        vals[method]=v;report[method]=dict(RMSE=float(np.sqrt(v.mean())),MAE=float(abs(e).mean()))
    report['hybrid_wins']=int((vals['hybrid']<vals['inpaint']).sum())
    rng=np.random.default_rng(7022);idx=rng.integers(len(x),size=(10000,len(x)))
    diff=np.sqrt(vals['hybrid'][idx].mean(1))-np.sqrt(vals['inpaint'][idx].mean(1))
    report['rmse_change_bootstrap95']=np.percentile(diff,[2.5,97.5]).tolist()
    (D/'real.json').write_text(json.dumps(report,indent=2))
    np.savez(D/'errors.npz',ids=ix,**vals)
    print(report)
if __name__=='__main__':
    import sys
    if 'train' in sys.argv:train()
    if 'test' in sys.argv:test()
