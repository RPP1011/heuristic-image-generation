"""Image-balanced linear ranking for sparse part masks. Run from wheel_relations/."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse, hashlib, time
from scipy.optimize import minimize
from model import (np, Path, load, json, fast, normalize, gather, batches, labels, M,
                   XY, S, point, view, info)

HERE=Path(__file__).resolve().parent
MODEL=HERE/'rank.npz'
OUTPUT=HERE/'predictions.json'
BLIND=HERE.parent/'blind.json'
METHODS={'primary':'ordered','center':'center','pooled':'pooled','balanced':'ordered','ridge':'ordered'}
def write(path,x):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(x,indent=2,allow_nan=False))
    temp.replace(path)

def rank_fit(x,y):
    """Fit each score with a listwise loss. x has already been centered per image."""
    n,m,d=x.shape
    flat=x.reshape(-1,d).astype('d')
    loss_target=y/y.sum(axis=1,keepdims=True)
    target_mean=flat.T@loss_target.ravel()/n
    cov=flat.T@flat/(n*m)
    penalty=float(.25*np.trace(cov)/d)
    w0=np.linalg.solve(cov.astype('d')+penalty*np.eye(d),target_mean)
    def f(w):
        logits=(flat@w).reshape(n,m)
        maximum=logits.max(axis=1,keepdims=True)
        exp=np.exp(logits-maximum)
        mass=exp.sum(axis=1,keepdims=True)
        value=float((maximum+np.log(mass/m)).mean()-target_mean@w+.5*penalty*(w@w))
        grad=flat.T@(exp/mass).ravel()/n-target_mean+penalty*w
        return value,grad.astype('d')
    result=minimize(f,np.zeros(d),method='L-BFGS-B',jac=True,
                    options={'maxiter':100,'gtol':2e-6,'ftol':1e-9})
    assert result.success and np.isfinite(result.fun) and result.fun<0, result.message
    log=dict(penalty=penalty,dimensions=d,iterations=result.nit,
             final_loss_minus_log_sites=float(result.fun),gradient_linf=float(abs(result.jac).max()),
             converged=bool(result.success),message=str(result.message))
    return result.x.astype('f'),w0.astype('f'),log

def fit(st,ids):
    labels0=labels(ids,load('targets'))
    reachable=labels0.any(1)
    train=[i for i,r in zip(ids,reachable) if r]
    y=labels0[reachable]
    meta=dict(total_images=len(ids),reachable=int(reachable.sum()),positive_sites=int(y.sum()),
              largest=int(y.sum(1).max()),unreachable=[i for i in ids if i not in train])
    assert len(ids)==58 and int(reachable.sum())==50 and int(y.sum())==1021
    # Materialize only the small batch at a time, then discard temporary activations.
    buf=np.empty((7,len(train),M,56),dtype='f')
    for i in range(0,len(train),4):
        batch=train[i:i+4]
        for j,a in enumerate(normalize(fast(gather(batch),st),st)):
            buf[j,i:i+len(batch)]=a
    params={'ridge':np.load('readout.npz')['ridge_ordered']}
    for name in ['center','pooled','primary']:
        x=view(buf,METHODS[name])
        x-=x.mean(1,keepdims=True,dtype='d')
        params[name],w0,meta[name]=rank_fit(x,y)
        if name=='primary':params['balanced']=w0
        info(name,meta[name])
        del x
    np.savez(MODEL,**params)
    meta['model_sha256']=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    write(HERE/'fit.json',meta)
    info('frozen',meta['model_sha256'])

def predict(ids,params,st,pred):
    for ii in batches(ids,6):
        z=normalize(fast(gather(ii),st),st)
        for i in ii:pred[str(i)]={}
        for arm in ['center','pooled','ordered']:
            x=view(z,arm)
            for key,which in METHODS.items():
                if which!=arm:continue
                scores=x@params[key]
                for i,raw in zip(ii,scores):
                    assert np.isfinite(raw).all()
                    pred[str(i)][key]=point(raw)
            del x

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit',action='store_true')
    parser.add_argument('--skip-blind',action='store_true')
    parser.add_argument('--wait',type=int,default=0,help='seconds to wait for new image list')
    args=parser.parse_args()
    assert S==(60,84,120,168) and M==4100
    groups=load('groups')
    st=dict(np.load('learned.npz'))
    if args.refit:fit(st,groups['cal'])
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==json.loads((HERE/'fit.json').read_text())['model_sha256']
    params=dict(np.load(MODEL))
    pred={}
    for g in ['cars','reserve','bikes']:
        predict(groups[g],params,st,pred);info('predicted',g,len(pred))
    assert len(pred)==743
    previous=load('predictions')
    assert all(np.allclose(a['ridge'],previous[i]['ridge_ordered'],atol=1.e-5) for i,a in pred.items())
    info('replayed all 743 historical ordered-ridge peaks')
    if not args.skip_blind:
        deadline=time.monotonic()+args.wait
        while not BLIND.exists() and time.monotonic()<deadline:time.sleep(2)
        if not BLIND.exists():raise FileNotFoundError(BLIND)
        extra=json.loads(BLIND.read_text())
        assert len(set(extra))==len(extra) and not set(extra).intersection(sum(groups.values(),[]))
        predict(extra,params,st,pred)
        assert len(pred)==743+len(extra)
        info('predicted blind',len(extra))
    write(OUTPUT,pred)
    info('done',len(pred))
if __name__=='__main__':main()
