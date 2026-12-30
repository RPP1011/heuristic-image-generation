"""Held-out test. Run after freezing the selection."""
from train import *

def nearest(x,fit):
    # All distances with float64 accumulation over 12,288 channels and pixels.
    a=x.flatten(1).double()
    b=fit.flatten(1).double()
    d=a.square().sum(1)[:,None]+b.square().sum(1)[None,:]-2*(a@b.T)
    return float((d.min(1).values.clamp_min(0)/a.shape[1]).sqrt().median())

def hashes(x):
    return {hashlib.sha256(r.tobytes()).digest() for r in pixels(x)}

def stats(x,ref,seed):
    parts=distance(quantiles(x,seed),ref)
    return {'distance':float(np.mean(parts)),'parts':parts,'spread':x.std(0).mean().item(),
            'gradient':x.mean(1).diff(dim=1).abs().mean().item()}

def evaluate(folder):
    bank=read(folder/'bank.npz')
    state=json.loads((folder/'history.json').read_text())
    records=[]
    for c,name in enumerate(CLASSES):
        fitset,valid,test,_,counts=load_data(c)
        base=read(folder/f'c{c}_r0000.npz')
        m=read(folder/state['active'][str(c)])
        smooth={**m,'params':m['params'].clone()}
        smooth['params'][0]=0.
        ridge={**m,'params':m['params'].clone()}
        ridge['params'][1]=0.
        draws=[]
        copies=0
        lookup=hashes(fitset)
        for j in range(3):
            seed=45031+c+j*100
            q=quantiles(test,seed)
            record={}
            for key,model in [('base',base),('smooth',smooth),('ridge',ridge),('full',m)]:
                x=sample(model,bank,512,seed)
                record[key]=stats(x,q,seed)
                if key=='full':
                    copies+=sum(hashlib.sha256(r.tobytes()).digest() in lookup for r in pixels(x))
                    if j==0: near=nearest(x,fitset)
            record['real']=stats(test,q,seed)
            draws.append(record)
        bad=measure(t.ones(384,3,64,64,device=D),quantiles(valid,93),93)
        assert not accept(state['history'][-1]['best'][c],bad)
        assert not accept(1.,np.nan)
        records.append(dict(name=name,counts=counts,selected=state['active'][str(c)],draws=draws,
                        exact_matches=copies,median_neighbor=near,real_neighbor=nearest(test,fitset),
                        rejected_blank=bad))
        print(c,{key:round(np.mean([r[key]['distance'] for r in draws]).item(),5) for key in record},flush=True)
    atomic_json(folder/'metrics.json',records)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('run'))
    evaluate(p.parse_args().out)
