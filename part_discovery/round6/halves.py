"""Exploratory stability after selection. Split the 16 selected photos and refit disjoint halves."""
from round6.parents import *
def main():
    out={};sheets=[]
    for k in ('relations0','reciprocal0','recur0','appearance0','consensus0'):
        f=np.load(R/'models'/(k+'.npz'))
        a=np.stack([crop(photo('train',int(q[0])),q) for q in f['selected']])
        ix=f['flipped'];a[ix]=a[ix,:,::-1]
        assert np.allclose(fit(a),f['fit'],atol=.0001)
        def predict(x):
            state=fit(x)
            return np.vstack([sample(state,530,1,0),sample(state,531,2)])
        b=np.stack([predict(x) for x in np.array_split(np.random.default_rng(2018).permutation(a),2)])
        sheets.append(np.hstack(b.reshape(-1,H,W)))
        def sim(x):return float((norm(x)[0]*norm(x)[1]).sum())
        out[k]={'mean_correlation':sim(b[:,0]),'upper_mean_correlation':sim(b[:,0,:39]),'mean_and_two_draws':'seed 531'}
    print(out)
    (R/'halves.json').write_text(json.dumps(out,indent=2))
    cv2.imwrite(str(R/'halves.png'),np.vstack(sheets))
if __name__=='__main__':main()
