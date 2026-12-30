"""A familiar codec as a reconstruction-only sanity check, including its file header."""
from round8.bench import *
def compress(x,limit):
    lo,hi=1,100;best=None
    while lo<=hi:
        m=(lo+hi)//2
        ok,b=cv2.imencode('.jpg',x[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,m])
        if b.nbytes<=limit:
            best=b;lo=m+1
        else:hi=m-1
    if best is None:return None
    return cv2.imdecode(best,cv2.IMREAD_COLOR)[:,:,::-1],best.nbytes
if __name__=='__main__':
    a=np.load(W/'all.npy',mmap_mode='r')[2048:]
    r={}
    for budget in [4096,16384]:
        q=[compress(x,budget) for x in a]
        pics,sizes=zip(*q)
        stats=metrics(a,np.stack(pics))
        r[budget]=dict(actual_bytes=float(np.mean(sizes)),psnr=float(stats['psnr'].mean()),ssim=float(stats['ssim'].mean()))
    print(r);(D/'jpeg.json').write_text(json.dumps(r,indent=1))
