"""Audit signed contributions at each primary peak from stored hard IDs."""
from scale import *
from relations import links,OFF,read

def explain(x,coordinates,st,ref):
    idx=np.flatnonzero((XY==np.array(coordinates[:3])).all(1)).item()
    wt=st['weights'][0].reshape(7,56)
    mu=np.vstack([ref['mu'][[0,4,5,6]],st['mu'][0]])
    sd=np.r_[ref['sd'][[0,4,5,6]],st['sd'][0]]
    wt=wt/sd[:,None]
    intercept=float(-np.sum(mu*wt))
    terms=[]
    def source(j,p,off,den,v0,v1):
        word,compound=map(int,x[p])
        u=float(v0[word]@wt[j,:24])/den
        v=float(v1[compound]@wt[j,24:])/den
        terms.append(dict(block=j,source_xy_view=XY[p].tolist(),dy_dx=off,word=word,
                          composition=compound,word_vote=u,composition_vote=v,net=u+v))
    source(0,idx,(0,0),1,ref['v0'],ref['v1'])
    for h in range(3):
        entries=[]
        for j in range(h*8,h*8+8):
            p,q=links()[j]
            m=np.searchsorted(q,idx)
            if m<len(q) and q[m]==idx:entries.append((p[m],j))
        for p,j in entries:source(h+1,p,OFF[j],len(entries),ref['t0'][j],ref['t1'][j])
    maps,count=mapping()
    for j,edges in enumerate(maps):
        for side,p,q in edges:
            m=np.searchsorted(q,idx)
            if m<len(q) and q[m]==idx:
                g=GROUP[j]
                source(g+4,p[m],DISP[j],float(count[g,idx]),st['tab0'][side,j],st['tab1'][side,j])
    total=intercept+sum(t['net'] for t in terms)
    error=abs(total-coordinates[3])
    assert error<1e-6,(error,coordinates)
    return dict(peak=coordinates,centering_offset=intercept,score_reconstructed=total,error=error,
                same_view=sum(t['net'] for t in terms if t['block']<4),
                cross_view=sum(t['net'] for t in terms if t['block']>=4),
                terms=sorted(terms,key=lambda a:-abs(a['net'])))

def main():
    rows=json.loads((HERE/'predictions.json').read_text())
    st=dict(np.load(HERE/'transfer.npz'));ref=dict(np.load('learned.npz'))
    if len(sys.argv)>1:
        i=sys.argv[1]
        print(json.dumps(explain(read(int(i)),rows[i]['primary'],st,ref),indent=2))
        return
    archived=load('predictions')
    mismatch=0;errors=[];peak_checks=[]
    for i,methods in rows.items():
        d=explain(read(int(i)),methods['primary'],st,ref)
        errors.append(d['error'])
        if i in archived:
            mismatch+=int(not np.array_equal(methods['baseline'][:3],archived[i]['ridge_ordered'][:3]))
            peak_checks.append(abs(methods['baseline'][3]-archived[i]['ridge_ordered'][3]))
    status=dict(traced=len(errors),max_abs_error=max(errors),baseline_checked=len(peak_checks),
                baseline_coordinate_mismatches=mismatch,baseline_max_score_diff=max(peak_checks))
    print(status)
    (HERE/'checks.json').write_text(json.dumps(status,indent=2))
if __name__=='__main__':main()
