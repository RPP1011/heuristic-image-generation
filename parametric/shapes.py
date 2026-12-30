"""Score the edited region alone against the target disk union."""
import json
import numpy as np
from pathlib import Path
from traces import read,data
from ops import index,walk,compile_doc
from program import Pen
from inverse import infer,refine

def raster(circles):
    y,x=np.ogrid[-72:73,-72:73]
    return np.logical_or.reduce([(x-a)**2+(y-b)**2<=r*r for a,b,r in circles])

def run():
    db=json.loads(Path('model.json').read_text())
    pen=Pen(db)
    motion=json.loads(Path('motion.json').read_text())
    trans={int(k):v for k,v in db['mapping'].items()}
    _,split=data()
    scores=[]
    fitted={}
    for i,doc in enumerate(read()):
        if split[i]<8:continue
        for h,(c,x,y,args) in enumerate(compile_doc(doc,pen.ops,trans,pen.slots)):
            if c<8:continue
            j,t,n=pen.slots[c-8]
            if n<2:continue
            truth=raster([(u,v,r+1) for r,u,v in walk(c,0,0,args,pen.ops,pen.slots)])
            def measure(turn=0,taper=1,axes=(0,0)):
                q=dict(axes=axes,op=j,count=n,tail=t,turn=turn,taper=taper)
                mask=raster(list(pen.run(q)))
                return float((truth&mask).sum()/(truth|mask).sum())
            m=motion[str(j)]
            flat=infer(pen,j,args,m,False)
            sim=infer(pen,j,args,m,True)
            neutral=dict(axes=[0.,0.],turn=0,taper=1)
            simple=refine(measure,[flat,neutral],False)
            both=refine(measure,[flat,sim,neutral],True)
            if split[i]==9:fitted[f'{i}-{h}']=both
            scores.append((split[i],j,measure(),measure(m['turn'],m['taper']),
                           measure(**flat),measure(**sim),measure(**simple),measure(**both)))
    a=np.array(scores)
    out={}
    for j in sorted(set(a[:,1])):
        b=a[a[:,1]==j]
        selected=bool(b[b[:,0]==8,3].mean()>b[b[:,0]==8,2].mean())
        out[int(j)]=dict(use_motion=selected)
    for split_id in (8,9):
        b=a[a[:,0]==split_id]
        out['val' if split_id==8 else 'test']=dict(calls=len(b),straight=float(b[:,2].mean()),
                     transformed=float(b[:,3].mean()),
                     fit_step=float(b[:,4].mean()),fit_similarity=float(b[:,5].mean()),
                     refined_step=float(b[:,6].mean()),refined_similarity=float(b[:,7].mean()),
                     selected=float(np.mean([r[3 if out[int(r[1])]['use_motion'] else 2] for r in b])))
    print(out)
    Path('fits.json').write_text(json.dumps(fitted)+'\n')
    Path('shapes.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':run()
