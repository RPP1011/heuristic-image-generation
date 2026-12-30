"""Directional log votes from visible neighboring L0 and L1 tokens only."""
import json,sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from round3.shared import hidden,valid,cases,load_case,target
from round3.structure.stats import DIR,OUT,ids

@lru_cache(None)
def state():
    with np.load(OUT/'structure.npz') as f:s={k:a.astype('f') if a.dtype=='e' else a for k,a in f.items()}
    s['colors']=s['rgb'].reshape(992,-1,3).mean(1)
    s['logprior']=np.log(s['prior'])
    return s

def geometry(y,x):
    a,b=np.mgrid[:9,:9].reshape(2,-1)
    return y//3+a,x//3+b

def cues(case,y,x):
    """Look outward until each ray first meets an entirely intact source."""
    s=state()
    q,r=geometry(y,x)
    outputs=[]
    for l,(grid,visible) in enumerate([('a','valid'),('b','valid_b')]):
        a=case[grid];v=case[visible]
        off=2*l
        rays=np.arange(1,25)[None,:]
        # Include two neighboring directions at each corner only if valid.
        obs=[]
        weights=np.zeros((8,len(q)),'f')
        for j,(dy,dx) in enumerate(DIR):
            yy=q[:,None]+dy*rays-off;xx=r[:,None]+dx*rays-off
            ok=(yy>=0)&(yy<len(a))&(xx>=0)&(xx<len(a))
            ok&=v[yy.clip(0,len(a)-1),xx.clip(0,len(a)-1)]
            d=ok.argmax(1)+1;keep=ok.any(1)
            p=q[keep]+dy*d[keep]-off;u=r[keep]+dx*d[keep]-off
            assert v[p,u].all()
            z=np.zeros(len(q),dtype=int);z[keep]=a[p,u]
            weights[j,keep]=1/(d[keep]**2*(dy**2+dx**2))
            obs.append(z)
        weights/=np.maximum(weights.sum(0),1e-9)
        base=np.zeros((len(q),992),'f')
        delta=np.zeros_like(base)
        for j,zz in enumerate(obs):
            base+=s[f'base{l}'][zz]*weights[j,:,None]
            delta+=s[f'delta{l}'][j,s[f'g{l}'][zz]]*weights[j,:,None]
        outputs.extend([base,delta])
    return outputs

def post(scores,weights):
    logits=state()['logprior']+sum(float(w)*s for w,s in zip(weights,scores) if w!=0)
    logits=logits-logits.max(-1,keepdims=True)
    np.exp(logits,out=logits)
    return logits/logits.sum(-1,keepdims=True)

def round8(x):return x.clip(0,255).round().astype('uint8')

def appearance(probs):
    return (probs@state()['colors']).ravel()

def render(a,w,b):
    return round8((a@w+b).reshape(36,36,3))

@lru_cache(None)
def readout():
    return dict(np.load(OUT/'fit.npz'))

def predict(case,y,x):
    """No clean targets, unmasked RGB, continuous z, or image identity are read."""
    params=readout()
    p=post(cues(case,y,x),params['primary_mix'])
    return render(appearance(p),params['primary_w'],params['primary_b'])

def fit():
    # Training speed-up: only gather source IDs whose entire support is undisturbed.
    # Check that masked encoding and the clean-grid training shortcut agree.
    start=time.time();samples=cases('discover')
    conf=['primary','tied','l0']
    # Infer likelihood strength from discovery samples without seeing any evaluation case.
    z=[];truth=[]
    for i,y,x in samples[::16]:
        a,b=ids(i)
        v=valid(y,x);vb=np.lib.stride_tricks.sliding_window_view(v,(5,5))[...,::2,::2].all((2,3))
        d=dict(a=a,b=b,valid=v,valid_b=vb)
        z.append(np.stack(cues(d,y,x))[:,[10,16,40,64,70]])
        truth.append(a[geometry(y,x)][[10,16,40,64,70]])
    z=np.concatenate(z,axis=1)
    truth=np.concatenate(truth)
    mix={}
    for arm,m in zip(conf,[[.6,.6,.4,.4],[.6,0,.4,0],[1,1,0,0]]):
        def loss(temp):
            p=post(z,np.asarray(m)*temp)
            return -np.log2(p[np.arange(len(truth)),truth]).mean()
        temp=min([.5,1.,1.5,2.,2.5,3.,4.,5.],key=loss)
        mix[arm]=np.array(m,dtype='f')*temp
    print('Temperature mixture',mix,flush=True)
    features={name:[] for name in conf};rgb=[]
    last=-1
    for j,(i,y,x) in enumerate(samples):
        if i!=last:
            a,b=ids(i)
            clean=target(i)
            last=i
        v=valid(y,x);vb=np.lib.stride_tricks.sliding_window_view(v,(5,5))[...,::2,::2].all((2,3))
        d=dict(a=a,b=b,valid=v,valid_b=vb)
        h=cues(d,y,x)
        for name,m in mix.items():features[name].append(appearance(post(h,m)))
        rgb.append(clean[y:y+36,x:x+36].ravel().copy())
        if (j+1)%160==0:print(j+1,round(time.time()-start,1),flush=True)
    y=np.stack(rgb).astype('f');my=y.mean(0);y-=my
    params={'global_rgb':my.reshape(36,36,3)}
    for name in conf:
        x=np.stack(features[name]);mx=x.mean(0);x-=mx
        g=x.T@x
        # Shrink to mitigate multicollinearity and long-range overfitting.
        g.flat[::len(g)+1]+=.5*g.trace()/len(g)
        w=np.linalg.solve(g.astype('d'),(x.T@y).astype('d')).astype('f')
        params[name+'_mix']=mix[name]
        params[name+'_w']=w
        params[name+'_b']=my-mx@w
    np.savez_compressed(OUT/'fit.npz',**params)
    print('Frozen',round(time.time()-start,1))
if __name__=='__main__' and sys.argv[1:]==['fit']:fit()

def evaluate(split='validate'):
    stem='confirm' if split=='confirm' else 'predictions'
    prefix='confirm_' if split=='confirm' else ''
    s=state();params=readout()
    methods=['primary','tied','l0','marginal']
    id_score={key:[] for key in methods}
    outputs={key:[] for key in methods+['prototype']}
    pred_ids={key:[] for key in methods}
    interior=[];true_ids=[];rgb=[]
    val=cases(split)
    for i,y,x in val:
        from round3.shared import source,encode,cache
        case=load_case(i,y,x) if (cache/f"{i}_{y}_{x}.npz").is_file() else encode(source(i),y,x)
        h=cues(case,y,x)
        keep=hidden(y,x)[geometry(y,x)]
        assert keep.sum()==hidden(y,x).sum()
        probs={key:post(h,params[key+'_mix']) for key in methods[:-1]}
        probs['marginal']=np.broadcast_to(s['prior'],(81,992))
        for name,p in probs.items():
            if name=='marginal':im=round8(params['global_rgb'])
            else:im=render(appearance(p),params[name+'_w'],params[name+'_b'])
            outputs[name].append(im)
        # Pure word prototype RGB overlap-add with no readout beyond the token means.
        tiles=(probs['primary']@s['rgb']).reshape(9,9,12,12,3)
        acc=np.zeros((36,36,3),'f');wt=np.zeros((36,36,1),'f')
        for a in range(9):
            for b in range(9):
                sl=np.s_[3*a:3*a+12,3*b:3*b+12]
                acc[sl]+=tiles[a,b];wt[sl]+=1
        outputs['prototype'].append(round8(acc/wt))
        # Clean values are accessed only after prediction.
        truth=ids(i)[0][geometry(y,x)][keep].astype(int)
        true_ids.append(truth);interior.append(keep)
        rgb.append(target(i)[y:y+36,x:x+36])
        for name,p in probs.items():
            p=p[keep]
            top=p.argmax(1)
            prob=p[np.arange(len(truth)),truth]
            pred_ids[name].append(top)
            id_score[name].append([float(-np.log2(prob).mean()),float((top==truth).mean()),float((np.argpartition(-p,4,axis=1)[:,:5]==truth[:,None]).any(1).mean())])
    np.savez_compressed(OUT/(stem+'.npz'),cases=np.array(val),**outputs)
    np.savez_compressed(OUT/(prefix+'tokens.npz'),cases=np.array(val),inside=interior,truth=true_ids,**pred_ids)
    stats={'interior_sites':int(np.sum(interior)),'scores':{},'paired_bits':{},'frame_scores':id_score,'id_columns':['bits','top1','top5']}
    for name,imgs in outputs.items():
        error=np.stack(imgs).astype('f')-np.stack(rgb)
        s0={'psnr':float(np.mean(10*np.log10(255**2/(error**2).mean((1,2,3))))),'mae':float(np.abs(error).mean())}
        if name in id_score:
            s0.update(dict(zip(stats['id_columns'],np.asarray(id_score[name]).mean(0).tolist())))
            d=np.array(id_score[name])[:,0]-np.array(id_score['primary'])[:,0]
            half=1.96*d.std(ddof=1)/np.sqrt(len(d))
            stats['paired_bits'][name]={'mean_improvement':float(d.mean()),'approx_ci':[float(d.mean()-half),float(d.mean()+half)]}
        stats['scores'][name]=s0
    (OUT/(prefix+'metrics.json')).write_text(json.dumps(stats,indent=2))
    print(stats['scores'],stats['paired_bits'])
if __name__=='__main__' and sys.argv[1:]==['eval']:evaluate()
if __name__=='__main__' and sys.argv[1:]==['confirm']:evaluate('confirm')
