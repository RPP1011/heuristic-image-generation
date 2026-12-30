"""Additional post hoc localization test with an intentionally generous null."""
from round6.evaluate import targets,overlaps
from round6.relations.run import *
from round6.shared import R,manifest
def experiment(split,m,T,seed,reps=4096):
    rng=np.random.default_rng(seed)
    b,ids,_=load(split)
    totals=np.zeros((reps,2),int)
    observed=np.zeros(2,int)
    for photo in np.unique(b[ids[0]==ANCHOR,0]):
        ii=np.flatnonzero(b[:,0]==photo)
        roles=ids[0,ii]==ANCHOR
        if roles.sum()<2:continue
        bb=b[ii];n=len(ii)
        e=edges(bb,np.full((1,n),ANCHOR))
        keep=matches(distance(e,m))
        adj=np.zeros((n,n),bool)
        adj[e['a'][keep],e['j'][keep]]=True
        adj |= adj.T.copy()
        ok=np.zeros_like(adj)
        for _,_,l,area in T[split,manifest[split][photo]]:
            h=np.stack([overlaps([int(t) for t in row[1:]],l,area)>=.2 for row in bb])
            for k in np.flatnonzero(h.any(axis=0)):
                ok |= h[:,k,None]&np.delete(h,k,axis=1).any(1)[None,:]
        ok &= adj
        octave=np.floor(np.log2(bb[:,3]))
        selected=[]
        for o in np.unique(octave[roles]):
            pool=np.flatnonzero(octave==o)
            k=int(roles[pool].sum())
            take=rng.random((reps,len(pool))).argpartition(k-1,axis=1)[:,:k]
            selected.append(pool[take])
        chosen=np.column_stack(selected)
        p,q=np.triu_indices(chosen.shape[1],k=1)
        for col,a in enumerate([adj,ok]):
            observed[col]+=a[roles][:,roles].any()
            totals[:,col]+=a[chosen[:,p],chosen[:,q]].any(1)
    selected_hits=json.loads((R/'metrics.json').read_text())[split]['relations0']['hit']
    prior=json.loads((HERE/'self_check.json').read_text())[split]
    assert totals[:,0].mean()==prior['mean'] and observed[0]==prior['hits']
    assert observed[1]>=selected_hits
    return dict(reps=reps,seed=seed,observed_any=observed.tolist(),selected_correct=selected_hits,
        null_mean=totals.mean(0).tolist(),null_max=totals.max(0).tolist(),
        null_ge_selected=int((totals[:,1]>=selected_hits).sum()))
if __name__=='__main__':
    T=targets()
    m=json.loads((HERE/'modes.json').read_text())[0]
    out={s:experiment(s,m,T,6912+i) for i,s in enumerate(SPLITS) if s in ['cars','bikes']}
    print(out)
    (R/'shuffle.json').write_text(json.dumps(out,indent=2))
