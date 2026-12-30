"""Exploratory falsification check. Reverse every direction without refitting any weight."""
from hough import *
from evaluate import merged,paired
def main():
    groups=load('groups');masks=load('targets')
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'));ht=dict(np.load('hough.npz'))
    order=np.arange(24).reshape(3,8)[:,::-1].ravel()
    for l in ('0','1'):
        st['t'+l]=st['t'+l][order].copy()
        ht['field'+l]=ht['field'+l][np.r_[0,1+order]].copy()
    out={};truth=load('verdict');pts={}
    for g in ['cars','reserve','bikes']:
        ids=groups[g];out[g]={}
        for ii in batches(ids,8):
            x=gather(ii);z=normalize(fast(x,st),st)
            v={'ridge_ordered':view(z,'ordered')@w['ridge_ordered'],'hough_ordered':scores(x,ht)['hough_ordered']}
            for j,i in enumerate(ii):
                pts[i]={k:point(a[j]) for k,a in v.items()}
        for k in v:
            normal=np.array([truth[str(i)][k] for i in ids])
            flipped=np.array([check(target(i,masks),[pts[i][k][:2]])[0] for i in ids])
            out[g][k]=dict(normal=int(normal.sum()),flipped=int(flipped.sum()),comparison=paired(normal,flipped))
        info(g,out[g])
    save('reversed',out);save('reversed_points',pts)
if __name__=='__main__':main()
