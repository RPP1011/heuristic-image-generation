"""Look for local image matches to the known source after replaying the guide warp."""
from weave import *
from concurrent.futures import ThreadPoolExecutor
def metrics(g,y):
    x=gray(g)/255.
    y=gray(y)/255.
    avg=lambda t:cv.GaussianBlur(t,(11,11),1.5)
    a,b=avg(x),avg(y)
    u,v=avg(x*x)-a*a,avg(y*y)-b*b
    w=avg(x*y)-a*b
    ssim=((2*a*b+.0001)*(2*w+.0009))/((a*a+b*b+.0001)*(u+v+.0009))
    d=(x-y)**2
    blocks=d.reshape(16,8,16,8).mean((1,3))
    return dict(ssim=round(float(ssim.mean()),6),error=round(float(np.sqrt(d.mean())),6),
                close=int((blocks<.05**2).sum()))
def main():
    ctx=read('holdout')
    H=read('fresh_hashes')
    traces={m:read(m+'_trace') for m in ['weave','bag']}
    def check(k):
        i,j=map(int,k.split('-'))
        seed=ctx[i]['seeds'][j]
        result={}
        for m in H:
            source=traces['bag' if m=='bag' else 'weave'][k]['ids'][0]
            raw=Path('fresh',m,k+'.png').read_bytes()
            assert sha(raw)==H[m][k][0]
            img=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)
            assert img.shape==(1024,1024,3)
            src=image(source)
            y=zoom(img.astype('f'),128)
            a=metrics(guide(src,128,seed),y)
            b=metrics(zoom(src,128),y)
            result[m+'/'+k]=max((a,b),key=lambda z:z['ssim'])
        return result
    with ThreadPoolExecutor(3) as pool:
        out={k:v for part in pool.map(check,sorted(H['weave'])) for k,v in part.items()}
    save('audit',out)
    print('checked',len(out))
if __name__=='__main__':main()
