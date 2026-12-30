"""Additional paired baseline with the training color covariance removed before the DCT."""
from round8.transform import *
from round8.bench import metrics
from round8.diagnose import delta
def main():
    arr=np.load(W/'all.npy',mmap_mode='r');x=arr[:2048];t=arr[2048:]
    m,Q=pca(x.reshape(-1,3));s={};a=cosine((x.astype('f')-m)@Q);fitorder(a,s,'rgb');del a
    y=cosine((t.astype('f')-m)@Q);mu=s['rgbmu'];order=np.argsort(-abs(y-mu),axis=1)
    tree=np.load(D/'perf.npz');outcome={}
    ix=np.random.default_rng(8804).integers(len(t),size=(5000,len(t)))
    for b in (1024,4096):
        j=order[:,:b*4//6];u=np.tile(mu,(len(y),1))
        np.put_along_axis(u,j,np.take_along_axis(y,j,axis=1),axis=1)
        rec=out(invcos(u)@Q.T+m);scores=metrics(t,rec)
        diff=delta(tree['tree_indexed_'+str(b)+'_psnr'],scores['psnr'],ix)
        outcome[b]={'psnr':float(scores['psnr'].mean()),'ssim':float(scores['ssim'].mean()),'tree_minus_color_dct':diff}
    (D/'color_dct.json').write_text(json.dumps(outcome,indent=2));print(outcome)
if __name__=='__main__':main()
