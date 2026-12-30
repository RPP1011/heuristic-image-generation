"""A randomization check that moves both roles of the repeated word together."""
from round6.relations.run import *


def check(split,m,seed,reps=4096):
    rng = np.random.default_rng(seed)
    b,ids,_ = load(split)
    total = np.zeros(reps,int)
    hits = 0
    for photo in np.unique(b[ids[0]==ANCHOR,0]):
        ii = np.flatnonzero(b[:,0]==photo)
        roles = ids[0,ii]==ANCHOR
        if roles.sum()<2:
            continue
        n = len(ii)
        e = edges(b[ii],np.full((1,n),ANCHOR))
        keep = matches(distance(e,m))
        adj = np.zeros((n,n),bool)
        adj[e['a'][keep],e['j'][keep]]=True
        adj |= adj.T.copy()
        hits += adj[roles][:,roles].any()
        octave = np.floor(np.log2(b[ii,3]))
        selected = []
        for o in np.unique(octave[roles]):
            pool = np.flatnonzero(octave==o)
            k = int(roles[pool].sum())
            take = rng.random((reps,len(pool))).argpartition(k-1,axis=1)[:,:k]
            selected.append(pool[take])
        chosen = np.column_stack(selected)
        p,q = np.triu_indices(chosen.shape[1],k=1)
        total += adj[chosen[:,p],chosen[:,q]].any(1)
    return dict(hits=int(hits),mean=float(total.mean()),seed=seed,reps=reps,
                upper_tail=float((1+(total>=hits).sum())/(reps+1)),
                central_95pct=np.quantile(total,[.025,.975]).tolist())


if __name__=='__main__':
    m = json.loads((HERE/'modes.json').read_text())[0]
    assert m['feature']=='context' and m['word']==ANCHOR
    out = {s:check(s,m,6912+i) for i,s in enumerate(SPLITS)}
    print(out)
    (HERE/'self_check.json').write_text(json.dumps(out,indent=2)+'\n')
