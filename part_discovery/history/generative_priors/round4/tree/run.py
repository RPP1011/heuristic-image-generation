"""Coarse-to-fine joint density for standardized feature grids."""
import sys
import json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = np.arange(53**2).reshape(53, 53)[::16, ::16].ravel()
D = 53**2 * 12


def stages():
    """Output flattened targets, parent sites and one-sided edge flags."""
    for d in (8, 4, 2, 1):
        m = 52 // d
        prev = {(0, 0)}
        for a, b in ((1, 1), (0, 1), (1, 0)):
            y, x = np.mgrid[a:m+1:2, b:m+1:2].reshape(2, -1)
            off = sorted((i*i+j*j, i, j) for i, j in product(range(-3, 4), repeat=2)
                         if ((i+a)%2, (j+b)%2) in prev and
                         i*i+j*j <= (10 if a == b else 5))
            parents = []
            edge = np.zeros_like(y, dtype=bool)
            for r, i, j in off:
                u, v = (a+i)%2, (b+j)%2
                yy = np.clip(y+i, u, m-(m-u)%2)
                xx = np.clip(x+j, v, m-(m-v)%2)
                if len(parents) < 4:
                    edge |= (yy != y+i) | (xx != x+j)
                parents.append(d*(yy*53+xx))
            yield d*(53*y+x), np.stack(parents, 1), edge
            prev.add((a,b))


def context(x, p):
    z = x[:,p].reshape(-1, len(p[0]), 12)
    # Use the same precision for bin membership in fitting, scoring and sampling.
    a = z[:,:4].astype(np.float64, copy=False)
    e = a[:,:,:3].var(1).mean(1) + np.square(a[:,:,3:]).mean((1,2))
    return z.reshape(len(z), -1), e


def logcomponents(x, w, L, mu=None):
    """Natural log of each weighted component, retaining normalization constants."""
    out = []
    for k, (weight, chol) in enumerate(zip(w, L)):
        z = (x if mu is None else x-mu[k]) @ np.linalg.inv(chol).T
        out.append(np.log(weight) - np.log(np.diag(chol)).sum()
                   - 0.5*(x.shape[1]*np.log(2*np.pi) + np.einsum('ij,ij->i', z, z)))
    return np.stack(out, 1)


def residual_model(r):
    """Regularized EM for a mixture of centered, full-rank Gaussians."""
    cov = r.T @ r / len(r)
    ridge = np.eye(12)*1e-7 + .001*cov
    energy = np.mean(r**2/(np.diag(cov)+1e-7), 1)
    k = np.searchsorted(np.quantile(energy, [.18,.55,.89]), energy)
    post = np.eye(4)[k]
    for step in range(6):
        count = post.sum(0) + 1.
        w = count/count.sum()
        L = np.stack([np.linalg.cholesky((r.T @ (r*v[:,None]) + cov)/n + ridge)
                      for n,v in zip(count,post.T)])
        if step < 5:
            lp = logcomponents(r, w, L)
            post = np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
    return w, L


def groups(e, edge, thresholds):
    g = np.searchsorted(thresholds, e)
    g[np.tile(edge, len(g)//len(edge))] = len(thresholds)+1
    return g


def fit(x):
    """Train one joint coarse distribution and one affine map per refinement."""
    x = x.reshape(-1, 53**2, 12)
    root = x[:,ROOT].astype(float)
    energy = (root[:,:,3:]**2).mean((1,2))
    z = root.reshape(len(root), -1)
    cov = np.cov(z.T)
    cuts = np.array_split(np.argsort(energy), 3)
    state = dict(root_w=np.array(list(map(len, cuts)))/len(z),
                 root_mu=np.stack([z[c].mean(0) for c in cuts]),
                 root_L=np.stack([np.linalg.cholesky(.55*np.cov(z[c].T)+.35*cov+
                                            .10*np.diag(cov.diagonal())+1e-6*np.eye(z.shape[1]))
                                  for c in cuts]))
    for s, (q,p,edge) in enumerate(stages()):
        u, e = context(x,p)
        y = x[:,q].reshape(-1,12).astype(float)
        # Chunking bounds memory while accumulating normal equations in float64.
        gram = np.zeros((u.shape[1]+1,)*2)
        cross = np.zeros((len(gram),12))
        for i in range(0,len(y),8192):
            chunk = u[i:i+8192]
            v = np.column_stack([chunk,np.ones(len(chunk))])
            gram += v.T @ v
            cross += v.T @ y[i:i+8192]
        lam = 1.e-5 + 1./len(y)
        reg = np.linalg.solve(gram + lam*len(y)*np.eye(len(gram)), cross)
        key = str(s)
        state[key+'W'] = reg
        r = y - (u @ reg[:-1]+reg[-1])
        del u
        state[key+'simple'] = np.linalg.cholesky(r.T @ r/len(r)+np.eye(12)*1e-7)
        cuts = np.quantile(e, [.08,.25,.5,.75,.93] if len(y)>20000 else [.3,.7])
        state[key+'cuts'] = cuts
        g = groups(e,edge,cuts)
        for j in range(len(cuts)+2):
            v = r[g==j]
            w, L = residual_model(v if len(v)>100 else r)
            state[key+'w'+str(j)] = w
            state[key+'L'+str(j)] = L
        print('fit stage',s, len(q), flush=True)
    return state


def save(state):
    np.savez_compressed(HERE/'weights.npz',**state)


def load():
    with np.load(HERE/'weights.npz') as f:
        return dict(f)


def draw(rng, n, w, L, mu=None):
    k = rng.choice(len(w), size=n, p=w)
    z = rng.standard_normal((n, L.shape[-1]))
    for j, chol in enumerate(L):
        idx = k==j
        z[idx] = z[idx] @ chol.T
    if mu is not None:
        z += mu[k]
    return z


def components(state, key, e, edge, simple):
    if simple:
        yield slice(None), np.ones(1), state[key+'simple'][None]
    else:
        cuts = state[key+'cuts']
        g = groups(e, edge, cuts)
        for j in np.unique(g):
            yield g==j, state[key+'w'+str(j)], state[key+'L'+str(j)]


def root_params(state):
    return state['root_w'], state['root_L'], state['root_mu']


def sample(state, n, seed, simple=False):
    """Generate complete grids. A phase can depend only on earlier sites."""
    rng = np.random.default_rng(seed)
    x = np.full((n, 53**2, 12), np.nan)
    x[:,ROOT] = draw(rng,n,*root_params(state)).reshape(n,-1,12)
    for s, (q,p,edge) in enumerate(stages()):
        key = str(s)
        u, e = context(x,p)
        W = state[key+'W']
        y = u @ W[:-1] + W[-1]
        for idx, w, L in components(state,key,e,edge,simple):
            y[idx] += draw(rng,len(y[idx]),w,L)
        x[:,q] = y.reshape(n,-1,12)
    return x.reshape(n,53,53,12)


def bits(state, x, simple=False):
    """Negative differential log2 density per standardized scalar."""
    n = len(x)
    x = x.reshape(n,53**2,12)
    lp = logsumexp(logcomponents(x[:,ROOT].reshape(n,-1),*root_params(state)),axis=1)
    for s, (q,p,edge) in enumerate(stages()):
        key = str(s)
        u, e = context(x,p)
        W = state[key+'W']
        r = x[:,q].reshape(-1,12) - (u @ W[:-1] + W[-1])
        logs = np.empty(len(e))
        for idx,w,L in components(state,key,e,edge,simple):
            logs[idx] = logsumexp(logcomponents(r[idx],w,L),axis=1)
        lp += logs.reshape(n,-1).sum(1)
    return -lp/(np.log(2)*D)


def validate():
    from round4.shared import grids
    state = load()
    x = grids('validate')
    result = {}
    for name, simple in [('tree',False), ('pooled',True)]:
        v = bits(state,x,simple)
        z = sample(state,64,41004,simple)
        assert np.isfinite(z).all() and np.isfinite(v).all()
        result[name] = dict(mean=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v)),
                            sample_std=z.std((0,1,2)).tolist(), sample_max_abs=np.abs(z).max(),
                            per_image=v.tolist())
        print(name,v.mean(),z.std((0,1,2)),np.abs(z).max())
    (HERE/'validation.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    if sys.argv[1:] == ['fit']:
        from round4.shared import grids
        save(fit(grids('discover')))
    elif sys.argv[1:] == ['validate']:
        validate()
    else:
        raise SystemExit('Use fit or validate')
