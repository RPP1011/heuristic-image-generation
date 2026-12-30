"""Distribution and independence checks on the frozen generator."""
from factors import *
from score import quantiles,distance
import json,hashlib

def features(x):
    # Match the 16 image statistics from the feature editor.
    g=x.mean(1)
    w=((.97-g)/.23).clamp(0,1)
    mass=w.sum((1,2))
    w=w/mass.clamp_min(1e-8)[:,None,None]
    def av(v):return (v*w).sum((1,2))
    xx,yy=grid(64)*32+31.5
    cx=av(xx);cy=av(yy)
    dx=xx-cx[:,None,None];dy=yy-cy[:,None,None]
    sx=av(dx**2).clamp_min(.01).sqrt();sy=av(dy**2).clamp_min(.01).sqrt()
    X=dx/sx[:,None,None];Y=dy/sy[:,None,None]
    return t.stack((cx,cy,sx,sy,av(X*Y),av(X*X*Y),av(g),av(x[:,0]-x[:,2]),
             av(x[:,1]-.5*(x[:,0]+x[:,2])),(av(g*g)-av(g)**2).clamp_min(0).sqrt(),
             av(g*X),av(g*Y),mass,g.diff(dim=1).abs().sum((1,2))/4096,
             av(x.amax(1)-x.amin(1)),av(X**3)),1)

def correlation(x):return t.corrcoef(features(x).T)
def score_output(x,q,ref,seed):
    parts=distance(quantiles(x,seed),q)
    return dict(distance=float(np.mean(parts)),parts=parts,spread=float(x.std(0).mean()),
                gradient=float(x.mean(1).diff(dim=1).abs().mean()),
                corr_error=float((correlation(x)-ref).abs().sum()/240))

def report(folder):
    results=[]
    for c,name in enumerate(CLASSES):
        m=read(folder/f'class{c}.npz')
        fit,valid,test,_,_,labels,counts=load(c)
        ref=correlation(test)
        hashes={hashlib.sha256(a.tobytes()).digest() for a in pixels(fit)}
        draws=[]
        for j in range(3):
            seed=45031+c+j*100
            q=quantiles(test,seed)
            z,noise,tags,ix=draw(m,512,seed)
            joint=render(m,z,noise)
            record={}
            for method,args in [('joint',(z,noise)),('separate',shuffle(z,noise,10000+seed)),
                                ('within_style',shuffle(z,noise,10000+seed,ix))]:
                sample=render(m,*args)
                record[method]=score_output(sample,q,ref,seed)
                if method!='joint':
                    for s in blocks.values():assert t.equal(z[:,s].sort(dim=0).values,args[0][:,s].sort(dim=0).values)
            record['exact_matches']=sum(hashlib.sha256(a.tobytes()).digest() in hashes for a in pixels(joint))
            record['real']=dict(spread=float(test.std(0).mean()),gradient=float(test.mean(1).diff(dim=1).abs().mean()))
            # Pair each source with another shoe drawn from the same category.
            layers=unpack(m,z,noise)
            ctl=[(0,),(1,),(2,),(3,),(4,5,6)]
            original=features(joint)
            norm=features(valid).std(0).clamp_min(1e-5)
            record['swaps']={}
            for (key,s),affected in zip(blocks.items(),ctl):
                zz=z.clone();zz[:,s]=zz[:,s].roll(1,0)
                eps=noise.roll(1,0) if key=='texture' else noise
                alt=unpack(m,zz,eps)
                assert all(t.equal(layers[i],alt[i]) for i in range(7) if i not in affected)
                img=compose(alt,m['params'])
                diff=(features(img)-original).abs()/norm
                record['swaps'][key]=dict(response=diff.mean(0).tolist(),
                    rgb_rms=float((img-joint).square().mean().sqrt()),
                    geometry_median=float(diff[:,:6].amax(1).median()),
                    geometry_pass=float((diff[:,:6].amax(1)<=.15).float().mean()))
            draws.append(record)
        results.append(dict(category=name,counts=counts,styles=len(m['weight']),draws=draws))
        print(name,[np.mean([r[k]['distance'] for r in draws]).item() for k in ('joint','separate','within_style')],flush=True)
    (folder/'quality.json').write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':report(Path('model'))
