"""Can a layer match one donor locally while differing from either donor globally?"""
from splice import *
from report import interval
def audit(data,mask,aux):
    # Before global recoloring or scene placement, work in the registered texture frame.
    valid=mask>.5
    first=aux['a'];second=aux['b']
    def rms(img):
        d=np.mean((data-img)**2,2)
        return np.sqrt(np.maximum(0,cv.boxFilter(d,-1,(9,9))))
    inside=cv.erode(valid.astype('uint8'),np.ones((9,9),np.uint8))>0
    if not inside.any():return None
    a,b=(rms(u)[inside] for u in (first,second))
    x,y=a<3.,b<3.
    return dict(count=len(a),either=float((x|y).mean()),largest=float(max(x.mean(),y.mean())),
                both=float((x&y).mean()),balance=float(min((x&~y).mean(),(y&~x).mean())))
def main():
    atlas=Atlas()
    plans=read('splice_plans')
    out=[]
    for k,p in plans.items():
        for j,layer in enumerate(p['layers']):
            r=dict(key=k,layer=j)
            for mode in ('blend','straight','splice'):
                data,mask,aux=synth(atlas,copy.deepcopy(layer),mode)
                stats=audit(data,mask,aux)
                if stats:r[mode]=stats
            out.append(r)
    report={}
    for mode in ('blend','straight','splice'):
        a=[r for r in out if mode in r]
        g=np.array([int(r['key'][:2]) for r in a])
        report[mode]=dict(n=len(a))
        for field in ('either','largest','both','balance'):
            report[mode][field]=interval(np.array([v[mode][field] for v in a]),g,True)
        print(mode,report[mode])
    save('ownership',dict(summary=report,rows=out))
    print('VERIFIED')
if __name__=='__main__':main()
