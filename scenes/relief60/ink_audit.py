"""Source overlap on shared interior tiles of the controlled foreground subject."""
from relief import *
from trial import Control
from etch import Pen,etched
from plan import read,save
from splice import synth

def flatten(x):return x.reshape(24,8,24,8,-1).transpose(0,2,1,3,4).reshape(576,-1)
def sim(x,y,keep):
    def h(z):return flatten(z-blur(z,2.))[keep]
    u,v=h(x),h(y)
    return float(np.sum(u*v)/max(1.e-6,np.linalg.norm(u)*np.linalg.norm(v)))
def compare(x,a,keep):
    err=np.sqrt(np.mean(flatten(x-a)**2,axis=1))[keep]
    return dict(detail=sim(x,a,keep),near=float(np.mean(err<5)),median=float(np.median(err)))
def main():
    e=Control()
    records={};pen=Pen()
    for prompt in read('focus')[::2]:
        for j,seed in enumerate(prompt['seeds']):
            p=e.plan(prompt['text'],seed)['layers'][0]
            a,mask,_=synth(e.atlas,p,'single')
            base=mask>.5
            valid=base.copy()
            fields={}
            for method in METHODS+('etch',):
                x,m=etched(pen,p) if method=='etch' else surface(e.lib,p,method)
                valid&=m>.5
                fields[method]=(x,m>.5)
            keep=flatten(valid).all(axis=1)
            assert keep.any()
            out=dict(tiles=int(keep.sum()),donors=p['donors'],term=prompt['term'])
            for method,(x,m) in fields.items():
                out[method]=compare(x,a,keep)
                out[method]['iou']=float((m&base).sum()/(m|base).sum())
                bare=etched(pen,dict(p,grain=0.))[0] if method=='etch' else surface(e.lib,dict(p,grain=0.),method)[0]
                out[method]['without_grain']=sim(bare,a,keep)
            records[f"{prompt['index']:02d}-{j}"]=out
    for method in METHODS+('etch',):
        print(method,{field:round(float(np.mean([q[method][field] for q in records.values()])),5)
                      for field in out[method]})
    print(len(records),sum(r['tiles'] for r in records.values()),'AUDIT')
    save('ink_audit',records)
    assert all(dict((k,v) for k,v in row.items() if k!='etch')==read('audit')[key] for key,row in records.items())
if __name__=='__main__':main()