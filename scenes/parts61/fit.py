"""Predict correspondence cost from geometry on 80 old categories. Test on 740 others."""
from parts import *
from plan import save
from cut import PERMS

from cut import attributes,predict

@lru_cache(48)
def normalized(lib,k):
    g=region(lib,k);x=gray(artwork(lib,k))
    pix=x[g>=0];z=(x-pix.mean())/max(10.,float(pix.std()))
    return g,np.clip(z,-3.,3.)

def error_table(lib,a,b,flip):
    g,x=normalized(lib,a);h,y=normalized(lib,b)
    if flip:h=h[:,::-1];y=y[:,::-1]
    table=np.empty((4,4))
    for i in range(4):
        for j in range(4):
            t,d=transport(g==i,h==j)
            table[i,j]=np.mean((x[t]-y[d])**2)
    return table

def selection(lib,test):
    for c,views in lib.db.items():
        if c.startswith('region')!=test:continue
        for view in views:
            chosen=set()
            for a,b,flip,_ in view['pairs']:
                pair=tuple(sorted((a,b)))
                if pair in chosen:continue
                chosen.add(pair)
                yield c,a,b,flip
                yield c,b,a,flip
                if len(chosen)==(1 if test else 2):break

def descriptors(lib,a,b,flip):
    u,v=[np.array(lib.recipe(i)['features']) for i in (a,b)]
    if flip:v=flipped(v)
    return u,v

def fit(lib):
    X=[];Y=[];labels=set()
    for c,a,b,f in selection(lib,False):
        labels.add(c)
        err=error_table(lib,a,b,f)
        attr=attributes(*descriptors(lib,a,b,f),lib.scale)
        # Center within each pair to remove its overall difficulty.
        X.append((attr-attr.mean(axis=(0,1))).reshape(16,-1))
        Y.append((err-err.mean()).reshape(-1))
    x=np.vstack(X);y=np.concatenate(Y)
    # Ridge regression with scale-invariant regularization, fixed before evaluation.
    norm=x.std(axis=0).clip(.001)
    z=x/norm
    weights=np.linalg.solve(z.T@z+len(x)*.025*np.eye(z.shape[1]),z.T@y)/norm
    print(len(labels),'training classes',len(X),'directed pairs',weights.round(4),flush=True)
    assert len(labels)==80
    return dict(weights=weights.round(9).tolist(),pairs=len(X),classes=len(labels))

def evaluate(lib,model):
    weights=np.array(model['weights'])
    rows=[]
    for c,a,b,f in selection(lib,True):
        u,v=descriptors(lib,a,b,f)
        # Only masks, reflection and the learned coefficients go into matching.
        geom=assign(u,v,lib.scale)[0]
        learned=predict(u,v,lib.scale,weights)
        y=error_table(lib,a,b,f)
        s=y[np.arange(4),PERMS].mean(1)
        rows.append(dict(group=c,a=a,b=b,reflection=f,geom=geom,learned=learned,
                 uniform=float(y.mean()),manual=float(y[np.arange(4),geom].mean()),
                 fitted=float(y[np.arange(4),learned].mean()),oracle=float(s.min())))
    assert len(rows)==1480 and len({r['group'] for r in rows})==740
    assert all(rows[i]['group']==rows[i+1]['group'] for i in range(0,len(rows),2))
    save('pairs',rows)
    x={k:np.array([r[k] for r in rows]).reshape(-1,2).mean(1) for k in ['uniform','manual','fitted','oracle']}
    from report import interval
    summary=dict(means={k:float(t.mean()) for k,t in x.items()},
                changed=sum(r['geom']!=r['learned'] for r in rows),
                paired={a+'_minus_'+b:interval(x[a]-x[b],np.arange(740)) for a,b in
                        [('manual','uniform'),('fitted','uniform'),('fitted','manual')]})
    print(summary)
    save('transfer',summary)
if __name__=='__main__':
    lib=Bank()
    model=fit(lib)
    save('weights',model)
    evaluate(lib,model)
    print('TESTED')