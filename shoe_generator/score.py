from engine import *

def features(rgb,seed):
    gen=t.Generator(device=D).manual_seed(seed)
    def project(x,n):
        x=x.flatten(1)
        return x@t.randn(x.shape[1],n,generator=gen,device=D)/(x.shape[1]**.5)
    a=1-pool(rgb,16)
    g=rgb.mean(1,keepdim=True)
    dx=g[:,:,1:,1:]-g[:,:,1:,:-1]
    dy=g[:,:,1:,1:]-g[:,:,:-1,1:]
    grad=pad((dx.square()+dy.square()).sqrt(),(0,1,0,1))
    color=rgb-g
    return [project(a,192),project(color,96)*2,project(pool(grad,8),128)*3,
            t.cat([grad.flatten(1).mean(1,keepdim=True)*5,grad.square().flatten(1).mean(1,keepdim=True).sqrt()*3,
                   color.abs().flatten(1).mean(1,keepdim=True)*6,a.mean((2,3))],1)]

def quantiles(x,seed):
    p=t.linspace(.005,.995,100,device=D)
    return [t.quantile(f,p,dim=0) for f in features(x,seed)]

def distance(q,ref):
    return [float((a-b).abs().mean()) for a,b in zip(q,ref)]

def measure(x,ref,seed):
    return np.mean(distance(quantiles(x,seed),ref)).item()
