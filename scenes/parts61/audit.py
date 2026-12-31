"""Measure actual replacement, novelty and dependence on the target's internal drawing."""
from draw import *
from plan import save
import copy

def cosine(x,y):
    return round(float(np.sum(x*y)/max(.0001,np.linalg.norm(x)*np.linalg.norm(y))),6)

class Hidden:
    def __init__(self,lib,a):self.lib,self.a=lib,a
    def get(self,k):
        v=self.lib.get(k)
        # The silhouette and two scalar contrast statistics are retained.
        return {f:v[f] for f in ('outline','rms')} if k==self.a else v
    def strokes(self,k):
        assert k!=self.a
        return self.lib.strokes(k)
    def recipe(self,k):return self.lib.recipe(k)

def main():
    lib=Bank()
    e=Painter('learned')
    rows={}
    for i,p in enumerate(read('focus')):
        if i%2:continue
        for j,seed in enumerate(p['seeds']):
            q=e.plan(p['text'],seed)['layers'][0]
            a,b=q['donors']
            src,g,h,_=compose(lib,q,'intact',True)
            valid=g>=0
            part=g==q['part']
            assert abs(part.sum()/valid.sum()-q['area'])<1.e-5
            target=gray(src)
            results={}
            for mode in ARMS[1:]:
                raw,_,_,used=compose(lib,q,mode,True)
                full=mode in ('all','scrambled','learned_all')
                pixels=valid if full else part
                if not full:assert np.array_equal(src[~pixels],raw[~pixels])
                else:
                    restricted=Hidden(lib,a)
                    assert np.array_equal(compose(restricted,q,mode)[0],compose(lib,q,mode)[0])
                changed=np.max(np.abs(raw-src),2)>12
                # Avoid contamination from invisible padding in high-pass comparisons.
                mask=cv.erode(valid.astype('uint8'),np.ones((7,7),'uint8'))>0
                if not mask.any():mask=valid
                def detail(x):
                    u=np.where(valid,x,0).astype('f')
                    smooth=blur(u,1.5)/np.maximum(.00001,blur(valid.astype('f'),1.5))
                    return (u-smooth)[mask]
                results[mode]=dict(changed=float(changed[valid].mean()),within=float(changed[pixels].mean()),
                    used=float(used.sum()/max(1,(h>=0).sum())),
                    highpass=cosine(detail(target),detail(gray(raw))))
            rows[f'{i:02d}-{j}']=dict(term=p['term'],part=q['part'],area=q['area'],methods=results)
    print('area',np.mean([r['area'] for r in rows.values()]))
    for mode in ARMS[1:]:
        print(mode,{f:round(float(np.mean([r['methods'][mode][f] for r in rows.values()])),5) for f in results[mode]})
    save('audit',rows)
    print('AUDITED',len(rows))
if __name__=='__main__':main()