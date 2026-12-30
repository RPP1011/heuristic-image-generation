"""Cross-image diagnostics. The scores below avoid training or tuning on test photographs."""
from round8.transform import *
def sizes(s,k):
    ix=s['treeorder'][:k];start=16;counts={'global':int((ix<16).sum())}
    for l in LEVELS[::-1]:
        end=start+(H//l)**2*(32 if l==4 else 48)
        counts[str(l)]=int(((ix>=start)&(ix<end)).sum());start=end
    return counts
def delta(a,b,idx):
    d=a-b
    return dict(mean=float(d.mean()),wins=int((d>0).sum()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
def stats(a):
    # Compare local edge variability on 8x8 blocks. This has no semantic interpretation.
    y=(a.astype('f')@np.array([.299,.587,.114],'f'))
    v=y.reshape(len(a),16,8,16,8).std((2,4))
    return dict(contrast=float(y.std((1,2)).mean()),within_block_sd=float(v.mean()),block_heterogeneity=float(v.std((1,2)).mean()),
           fraction_saturated=float(np.mean((a==0)|(a==255))))
def main():
    s=dict(np.load(D/'state.npz'));p=dict(np.load(D/'perf.npz'))
    gen=dict(np.load(D/'generated.npz'));x=np.load(W/'all.npy',mmap_mode='r')
    idx=np.random.default_rng(8804).integers(256,size=(5000,256))
    statsout={'by_budget':{}}
    for k in BUDGETS:
        v={}
        for name,aa,bb in [('dense','tree','cos'),('indexed','tree_indexed','cos_indexed'),('dense_to_sparse','tree_indexed','tree')]:
            v[name]=delta(p[aa+'_'+str(k)+'_psnr'],p[bb+'_'+str(k)+'_psnr'],idx)
        v['allocation']=sizes(s,k)
        statsout['by_budget'][k]=v
    v=np.load(D/'prediction.npz')
    statsout['predict_delta_psnr']=delta(v['predicted_psnr'],v['simple_psnr'],idx)
    statsout['predict_delta_ssim']=delta(v['predicted_ssim'],v['simple_ssim'],idx)
    statsout['images']={k:stats(a) for k,a in dict(real=x[2048:],**gen).items()}
    statsout['distribution']={k:np.quantile(p[k+'_psnr'],[.1,.5,.9]).tolist() for k in ['tree_1024','tree_indexed_1024','tree_indexed_4096']}
    flat=x[:2048].reshape(2048,-1).astype('f')
    flat-=flat.mean(1,keepdims=True)
    flat/=np.linalg.norm(flat,axis=1,keepdims=True).clip(min=.0001)
    for k,a in dict(real=x[2048:],**gen).items():
        q=a.reshape(len(a),-1).astype('f')
        q-=q.mean(1,keepdims=True);q/=np.linalg.norm(q,axis=1,keepdims=True).clip(min=.0001)
        mx=(q@flat.T).max(1)
        statsout['images'][k]['nearest_train_mean']=float(mx.mean())
        statsout['images'][k]['nearest_train_max']=float(mx.max())
    (D/'diagnostics.json').write_text(json.dumps(statsout,indent=2))
    print(statsout['predict_delta_psnr'],statsout['images'])
if __name__=='__main__':main()
