"""Trace each ridge peak through all contributing feature IDs. Check spatial coverage."""
from model import *
from evaluate import merged
def explain(X,point,st,w):
    # 1 center + 3 rings x 8 directions. Retain the two levels separately.
    xy=np.asarray(point[:3])
    j=np.flatnonzero((XY==xy).all(1)).item()
    W=w['ridge_ordered'].reshape(4,56)
    mu=st['mu'][[0,4,5,6]];sd=st['sd'][[0,4,5,6]]
    bias=float(-np.sum(mu*W/sd[:,None]))
    W=W/sd[:,None]
    terms=[]
    def add(h,key,index,pos,names):
        a,b=X[pos]
        terms.append([index,int(a),int(b),float(names[0][a]@W[h,:24]/key),float(names[1][b]@W[h,24:]/key)])
    add(0,1,-1,j,[st['v0'],st['v1']])
    for h in range(3):
        possible={}
        for k in range(8*h,8*h+8):
            p,q=links()[k];where=np.searchsorted(q,j)
            if where<len(q) and q[where]==j:possible[k]=p[where]
        for k,pos in possible.items():add(h+1,len(possible),k,pos,[st['t0'][k],st['t1'][k]])
    error=abs(sum(x[-1]+x[-2] for x in terms)+bias-point[-1])
    assert error<1.e-5,error
    return dict(bias=bias,terms=terms,error=error)
def main():
    annotations=load('targets');pred=merged();good=load('verdict')
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'))
    groups=load('groups');details={};out={}
    for g in ('cars','reserve','bikes'):
        ids=groups[g]
        for i in ids:
            mask=target(i,annotations)
            result=explain(read(i),pred[str(i)]['ridge_ordered'],st,w)
            result['frac']=float(mask.mean())
            result['available']=int(check(mask,XY[:,:2]).sum())
            details[i]=result
        out[g]={'without_sites':sum(details[i]['available']==0 for i in ids),'all':len(ids),'median_area':float(np.median([details[i]['frac'] for i in ids]))}
        for small in [True,False]:
            keep=[str(i) for i in ids if (details[i]['frac']<.005)==small]
            out[g]['under_0.5pct' if small else 'at_least_0.5pct']=dict(n=len(keep),hits={k:sum(good[i][k] for i in keep) for k in ['former','ridge_center','ridge_pooled','ridge_ordered','hough_ordered']})
    print(out)
    print('Max reconstruction error',max(x['error'] for x in details.values()))
    save('details',details);save('coverage',out)
if __name__=='__main__':main()
