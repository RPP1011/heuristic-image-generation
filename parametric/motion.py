"""Estimate turning and changes in size from actual repetitions, using no labels."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import json
from traces import read,data
from ops import compile_doc,walk,index

def fit():
    db=json.loads(Path('model.json').read_text())
    ops=db['ops']
    trans={int(k):v for k,v in db['mapping'].items()}
    slots=index(ops)
    obs=defaultdict(list)
    def visit(j,t,n,x,y,args):
        if n<2:return
        # All repeated heads here are primitive stamps. Use the signed
        # angle between successive steps and log ratio of stamp radii.
        op=ops[j]
        assert op['head']<8
        d=np.array([s[:2] for s in args[0]])+np.array(op['offset'])*8
        z=d[:,0]+1j*d[:,1]
        widths=np.array([2*op['head']+1+s[2] for s in args[0]])
        for a,b,r,q in zip(z,z[1:],widths,widths[1:]):
            if abs(a)*abs(b)>0:
                obs[j].append([np.angle(b/a),np.log(q/r)])
    _,s=data()
    for i,d in enumerate(read()):
        if s[i]>=8:continue
        for node in compile_doc(d,ops,trans,slots):list(walk(*node,ops,slots,visit))
    out={}
    for j,values in sorted(obs.items()):
        angle,logscale=np.array(values).T
        z=np.exp(1j*angle).mean()
        out[j]=dict(pairs=len(angle),turn=round(float(np.angle(z,deg=True)),3),
                    concentration=round(float(abs(z)),4),
                    taper=round(float(np.exp(logscale.mean())),5))
    print(out)
    Path('motion.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':fit()
