import argparse,json,itertools
from factors import *
from score import measure,quantiles
from PIL import Image

def fitall(folder):
    folder.mkdir(exist_ok=True)
    history=[]
    rows=[]
    for c in range(6):
        train,valid,_,lo,hi,tags,counts=load(c)
        z,decoder=fields(train,lo,hi)
        ref=quantiles(valid,93)
        best=float('inf')
        trial=[]
        for k in (12,24,40,64):
            model=fit(z,tags[:len(train)],decoder,k,25000+c*100+k)
            v=unpack(model,*draw(model,384,2026+c)[:2])
            for spec in itertools.product((5.,9.,15.,23.),(.85,1.15,1.45),(.45,.65,.75,1.,1.35)):
                value=measure(compose(v,spec),ref,93)
                trial.append([k,*spec,value])
                if value<best:
                    best=value; chosen=k; keep=dict(model,params=tensor(spec))
        assert np.isfinite(best)
        save(folder/f'class{c}.npz',keep)
        hist=dict(category=CLASSES[c],counts=counts,style_count=chosen,score=best,params=keep['params'].tolist(),trials=trial)
        history.append(hist)
        print(c,chosen,best,hist['params'],keep['tag_counts'].tolist(),flush=True)
        rows.append(np.concatenate(pixels(render(keep,*draw(keep,8,123+c*100)[:2])),axis=1))
    (folder/'validation.json').write_text(json.dumps(history,indent=2))
    preview=Image.fromarray(np.concatenate(rows,axis=0))
    preview.resize((1024,768),Image.Resampling.NEAREST).save(folder/'samples.png')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    folder=parser.parse_args().out
    if folder.exists() and any(folder.iterdir()):raise SystemExit('Use a fresh directory for a new candidate.')
    fitall(folder)
