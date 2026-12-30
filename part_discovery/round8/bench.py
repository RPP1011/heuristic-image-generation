from round8.transform import *
from scipy.ndimage import gaussian_filter
from time import monotonic
start=monotonic()
def log(*a):print(round(monotonic()-start,2),*a,flush=True)
def metrics(a,b):
    # RGB PSNR per frame and SSIM on grayscale with an 11x11 window.
    a=a.astype('f');b=b.astype('f')
    e=((a-b)**2).mean((1,2,3))
    results={'psnr':10*np.log10(255**2/np.maximum(e,1e-9)),'mse':e}
    x=a@np.array([.299,.587,.114],'f');y=b@np.array([.299,.587,.114],'f')
    def blur(v):return gaussian_filter(v,(0,1.5,1.5),radius=(0,5,5))
    mx,my=blur(x),blur(y)
    g=(2*mx*my+6.5025)*(2*(blur(x*y)-mx*my)+58.5225)
    f=(mx*mx+my*my+6.5025)*(blur(x*x)+blur(y*y)-mx*mx-my*my+58.5225)
    results['ssim']=(g/f)[:,5:-5,5:-5].mean((1,2))
    return results
def fullpca(train,test,s,record):
    f=train.reshape(len(train),-1).astype('f')
    m=f.mean(0);f-=m
    g=test.reshape(len(test),-1).astype('f')-m
    log('full covariance')
    ev,u=np.linalg.eigh((f@f.T).astype('d'))
    v=u[:,::-1].T.astype('f')/np.sqrt(np.maximum(ev[::-1,None],.01)).astype('f')
    recon=np.tile(m,(len(g),1))
    last=0
    for k in [6,64,256,1024]:
        if k>=len(train):break
        for i in range(last,k,128):
            b=v[i:min(i+128,k)]@f
            recon+=(g@b.T)@b
            if k==6:s['globalbasis']=b;s['globalmean']=m
        record('full',k,recon.reshape(test.shape))
        last=k
def benchmark(train,test,write=True):
    s={};scores={};stats={};gallery={'original':test[:12]}
    def record(name,k,a):
        pic=out(a);idx=name+'_'+str(k)
        r=metrics(test,pic);stats[idx]={key:float(val.mean()) for key,val in r.items()}
        for t,v in r.items():scores[idx+'_'+t]=v
        log(idx,round(stats[idx]['psnr'],3),round(stats[idx]['ssim'],4))
        gallery[idx]=pic[:12]
    for name in ['tree','cos']:
        if name=='tree':v=forward(train,s,True)
        else:v=cosine(train)
        fitorder(v,s,name);del v
        log(name,'trained')
        t=forward(test,s) if name=='tree' else cosine(test)
        inv=(lambda a:inverse(a,s)) if name=='tree' else invcos
        assert np.array_equal(out(inv(t)),test)
        mu=s[name+'mu']
        y=t-mu
        # full float32 amplitudes cost four bytes, optional uint16 indices two more.
        order=np.argsort(-abs(y),axis=1)
        for k in BUDGETS:
            ds=np.tile(mu,(len(t),1));ix=s[name+'order'][:k];ds[:,ix]=t[:,ix]
            record(name,k,inv(ds))
            ss=np.tile(mu,(len(t),1));j=order[:,:k*4//6]
            np.put_along_axis(ss,j,np.take_along_axis(t,j,axis=1),axis=1)
            record(name+'_indexed',k,inv(ss))
        del ds,ss,y,t,order
    fullpca(train,test,s,record)
    if write:
        for k,file in [('state',s),('perf',scores),('gallery',gallery)]:np.savez_compressed(D/(k+'.npz'),**file)
        (D/'results.json').write_text(json.dumps(stats,indent=2))
    return s
def main():
    import sys
    smoke='smoke' in sys.argv
    if smoke:
        rows=json.loads((W/'plan.json').read_text())
        rows=[r for r in rows if (W/'jpg'/r['file_name']).exists()][:288]
    else:rows=json.loads((D/'collection.json').read_text())
    arr=np.stack(list(images(rows)));log('ready',arr.shape)
    split=256 if smoke else 2048
    if not smoke:np.save(W/'all.npy',arr)
    benchmark(arr[:split],arr[split:],not smoke)
if __name__=='__main__':main()
