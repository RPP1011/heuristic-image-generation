"""Jointly evaluate committed point predictions and verify candidate locations and references."""
from relations import *
from evaluate import paired
import hashlib
rd=Path('round2')
def read(name):return json.loads((rd/(name+'.json')).read_text())
def summary():
    groups={k:load('groups')[k] for k in ['cars','reserve','bikes']}|read('new_groups')
    targets=load('targets')|read('new_masks')
    ids=sum(groups.values(),[])
    assert len(set(ids))==len(ids)==1043
    methods={}; hashes={}
    for name,path in [('base','reference'),('scale','scale/predictions'),('context','context/predictions'),('readout','readout/predictions')]:
        a=read(path)
        assert set(map(int,a))==set(ids),name
        hashes[name]=hashlib.sha256((rd/(path+'.json')).read_bytes()).hexdigest()
        for k in a[str(ids[0])]:
            v=np.array([a[str(i)][k] for i in ids])
            assert np.isfinite(v).all()
            if k!='fixed':
                assert np.isin(v[:,2],S).all()
                coords=v[:,:2]*v[:,2:3]/3-4
                assert np.max(abs(coords-np.rint(coords)))<1.e-5
                assert (coords>=-1.e-5).all() and (coords<v[:,2:3]/3-7-1.e-5).all()
            methods[name+'_'+k]=v
    reference=methods['base_ridge_ordered']
    for key in ('scale_baseline','readout_ridge'):
        if key in methods:
            print(key,'replay',np.isclose(methods[key][:,:3],reference[:,:3]).all(1).sum(),'/',len(ids))
    tests={'scale_primary':'scale_tied','context_primary':'context_additive','readout_primary':'base_ridge_ordered'}
    keys=list(methods)
    results={};out={}
    for group,ii in groups.items():
        sel=np.array([ids.index(i) for i in ii])
        loc=np.stack([v[sel,:2] for v in methods.values()])
        ok=np.array([check(target(i,targets),loc.reshape(-1,2)).reshape(len(keys),-1) for i in ii])
        hit={key:ok[:,j,:].diagonal() for j,key in enumerate(keys)}
        for n,i in enumerate(ii):out[i]={k:bool(v[n]) for k,v in hit.items()}
        result={}
        for j,k in enumerate(keys):
            h=hit[k];row=dict(hits=int(h.sum()),n=len(ii),rate=float(h.mean()),shuffled=float(ok[:,j,:].mean()),vs_ridge=paired(h,hit['base_ridge_ordered']))
            if k in tests:row['vs_control']=paired(h,hit[tests[k]])
            result[k]=row
        results[group]=result
        print(group,' '.join(f'{k}={v["hits"]}' for k,v in result.items()))
        for k in tests:
            print(k,*[(name,result[k][name]['wins'],result[k][name]['losses'],round(result[k][name]['p'],5)) for name in ['vs_control','vs_ridge']])
    save('round2/scores',results);save('round2/hits',out);save('round2/prediction_sha256',hashes)
    previous=load('verdict')
    assert all(out[i]['base_ridge_ordered']==previous[str(i)]['ridge_ordered'] for i in ids[:743])
if __name__=='__main__':summary()
