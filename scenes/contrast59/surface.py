"""Measure reuse on the actual registered object surfaces before color edits."""
from contrast import *
def tiles(x):
    return x.reshape(24,8,24,8,-1).transpose(0,2,1,3,4).reshape(576,-1)
def measure(x,a,b,keep):
    def errors(y):return np.sqrt(np.mean(tiles(x-y)**2,axis=1))[keep]
    def detail(y):return tiles(y-blur(y,2.))[keep]
    def sim(u,v):
        return float(np.sum(u*v)/max(1.e-6,np.linalg.norm(u)*np.linalg.norm(v)))
    ea,eb=errors(a),errors(b)
    return dict(near_a=float(np.mean(ea<5)),near_b=float(np.mean(eb<5)),
                near_either=float(np.mean(np.minimum(ea,eb)<5)),
                detail_a=sim(detail(x),detail(a)),detail_b=sim(detail(x),detail(b)))
def main():
    E=Engine('whole')
    rows={}
    plans=read('focus_whole')
    for prompt in read('focus')[::2]:
        for j in [0,1]:
            key=f"{prompt['index']:02d}-{j}"
            p=plans[key]['layers'][0]
            assert p['kind']=='region'+prompt['target']
            x,m,r=synth(E.atlas,dict(p),'straight')
            y,n=bands(E.atlas,dict(p))
            a,b=r['a'],r['b']
            valid=(m>.5)&(n>.5)&(r['ma']>0)&(r['mb']>0)
            keep=tiles(valid).all(axis=1)
            if not keep.any():continue
            rows[key]=dict(term=prompt['term'],images=p['images'],tiles=int(keep.sum()),
                named=measure(x,a,b,keep),whole=measure(y,a,b,keep))
    for m in ['named','whole']:
        print(m,len(rows),sum(r['tiles'] for r in rows.values()),
              {k:round(float(np.mean([r[m][k] for r in rows.values()])),5)
               for k in next(iter(rows.values()))[m]})
    save('surface',rows)
if __name__=='__main__':main()