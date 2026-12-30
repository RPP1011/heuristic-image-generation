"""Learn text-conditioned whole-image priors and compare matched draws across samplers."""
from coco_fit import *
def T(x): return t.as_tensor(x,device='cuda',dtype=t.float32)
import re, io
from PIL import Image
prompts=['A passenger airplane in the blue sky','A zebra standing on green grass','A boat sailing on the ocean','A snowy mountain with skiers',
         'A yellow bus on a city street','A pizza with cheese','A train on railroad tracks','A giraffe near trees',
         'A vase of colorful flowers','A wave with a surfer','A bathroom with a toilet','A kitchen with a refrigerator',
         'A baseball game on a field','A brown horse in a pasture','A clock on a tower','A banana on a table']
keywords=['airplane','zebra','boat','snow','bus','pizza','train','giraffe','vase','surf','toilet','kitchen','baseball','horse','clock','banana']
modes=['local','uniform','attention']
def tokens(s):
    return {w.rstrip('s') for w in re.findall('[a-z]+',s.lower()) if len(w)>2 and w not in 'the with and for are out his her near has its that from some'.split()}
def metadata(ids):
    meta=[item for i in ids for item in json.loads(Path(f'cap{i}.json').read_text())]
    words=[tokens(' '.join(caps)) for _,caps in meta]
    score=np.array([[len(tokens(p)&w)+3*any(v.startswith(k) for v in w) for p,k in zip(prompts,keywords)] for w in words])
    valid=np.array([[any(v.startswith(k) for v in w) for k in keywords] for w in words])
    return score,valid
def init(code,x,n):
    # Fit one whole-frame Gaussian per prompt using 96 caption matches. Draw
    # from 40 principal axes. No source crop, patch retrieval or stitching.
    rng=np.random.default_rng(71);draw=[]
    for j in range(len(prompts)):
        sel=np.argsort(-code[:,j]-rng.random(len(code)))[:96]
        a=x[sel].flatten(1)
        m=a.mean(0);a=a-m
        ev,u=t.linalg.eigh(a@a.T)
        basis=(u[:,-40:].T@a)/(95**.5)
        draw.append(m+t.randn(n,40,device='cuda')@basis)
    return t.stack(draw,1).reshape(-1,3,128,128)
def desc(x):
    # A separate descriptor for evaluation. RGB means, local standard deviations
    # and eight orientation bins. No dictionary or generator parameters used.
    a=F.avg_pool2d(x,16)
    b=(F.avg_pool2d(x*x,16)-a.square()).clamp_min(0).sqrt()
    mono=x.mean(1)
    dx=mono[:,1:-1,2:]-mono[:,1:-1,:-2];dy=mono[:,2:,1:-1]-mono[:,:-2,1:-1]
    z=t.stack([dx*np.cos(k*np.pi/4)+dy*np.sin(k*np.pi/4) for k in range(8)],1).clamp_min(0)
    edge=F.avg_pool2d(z,21)
    return t.cat([a.flatten(1),b.flatten(1)*2,edge.flatten(1)*4],1)
def descriptions(x):return t.cat([desc(i) for i in x.split(64)])
def load_model():
    d=np.load('params.npz')
    return [([T(d[f'l{i}_{k}']) for k in range(3)],[T(d[f'l{i}_{k}']) for k in range(3,6)]) for i in range(4)]
def sample(z,params):
    x0=z+noise_levels[0]*t.randn_like(z)
    out=[]
    for k in range(3):
        x=x0.clone()
        for i,s in enumerate(noise_levels):
            fit,ws=params[i]
            step=(noise_levels+[0])[i+1]-s
            for a in x.split(48):
                b=design(a,s,fit)
                v=b[0] if k==0 else t.cat([b[0],b[k]],1)
                a.add_(-step*pixels(v@ws[k]))
        out.append(x.clamp(0,1))
    return out
def judge(f,valid):
    # Multiclass one-vs-rest kernel ridge evaluated via fixed Fourier features.
    scale=distance(f[:512],f[:512]).median().sqrt()
    mu=f.mean(0)
    w=t.randn(f.shape[1],2048,device='cuda')/scale
    bias=t.rand(2048,device='cuda')*2*np.pi
    def embed(x):return ((x-mu)@w+bias).cos()
    X=embed(f); y=T(valid)
    y=y/y.mean(0)-1
    mat=t.linalg.solve(X.T@X+t.eye(X.shape[1],device='cuda')*240,X.T@y)
    return lambda z:embed(z)@mat,scale
def kernel(a,b):return (-distance(a,b).clamp_min(0)/(2*scale**2)).exp()
def paired(k):return (k.sum()-k.trace())/(len(k)*(len(k)-1))
def comparison(g,ref):
    K=kernel(g,ref)
    return float(paired(kernel(g,g))+paired(kernel(ref,ref))-2*K.mean())
if __name__=='__main__':
    t.manual_seed(352)
    ids=range(8);x=images(ids)
    score,valid=metadata(ids);_,test=metadata([-1])
    log('caption matches',valid.sum(0))
    xm=images([-1]);z=init(score,x,128)
    versions=sample(z,load_model())
    clf,scale=judge(descriptions(x),valid)
    ref=descriptions(xm)
    good=test.sum(1)==1
    ref1=ref[good]
    labels=T(test[good]).argmax(1)
    truepred=clf(ref1).argmax(1)
    log('n',len(ref1),'real accuracy',float((truepred==labels).float().mean()))
    npz={'real_pred':truepred.cpu().numpy(),'real_label':labels.cpu().numpy(),'prompts':prompts}
    result={}
    for name,data in zip(modes+['gaussian'],versions+[z.clamp(0,1)]):
        f=descriptions(data)
        label=t.arange(len(data),device='cuda')%16
        pred=clf(f).argmax(1)
        acc=float((pred==label).float().mean())
        npz[name]=pred.cpu().numpy()
        result[name]=dict(hits=int((pred==label).sum()),n=len(pred),accuracy=acc,
           mmd2=comparison(f,ref1),matched_distance=float(distance(f,ref1).masked_fill(label[:,None]!=labels[None,:],float('inf')).min(1).values.mean()),
           delta=float((data-versions[2]).abs().mean()*255))
        log(name,result[name])
    np.savez('generation.npz',**npz)
    Path('scores.json').write_text(json.dumps(result,indent=2))
    strip=t.stack([z.clamp(0,1)[:32],*[v[:32] for v in versions]],1)
    arr=(strip*255).round().byte().permute(0,1,3,4,2).cpu().numpy()
    for j in range(2):
        mat=arr[16*j:16*j+16].transpose(0,2,1,3,4).reshape(2048,512,3)
        Image.fromarray(mat).save(f'grid{j}.png')
    log('done')
