"""Audit map agreement with selected layouts, semantic area recall, and exact replay."""
import json,cv2 as cv,numpy as np
from field import fields
from plan import read,save,sha
from vista import Vista,METHODS
from stream import encode
def run(g):
    ps=read('natural' if g=='natural' else 'holdout')
    db=fields();results={}
    assert not set(db.ids)&{p.get('image') for p in ps}
    for m in METHODS:
        rows=read(g+'_'+m)
        e=Vista(m)
        checked=[]
        for i in [0,len(ps)//2,len(ps)-1]:
            for j,seed in enumerate(ps[i]['seeds']):
                k=f'{i:02d}-{j}'
                assert rows[k]['sha']==sha(encode(e.render(e.plan(ps[i]['text'],seed))))
                checked.append(k)
        records={}
        for k,r in rows.items():
            q=r['field']
            if not q:continue
            assert db.ids[q['rows']].tolist()==q['images']
            grid=db.fuse(q)
            assert sha(grid.tobytes())==q['digest']
            maps=[cv.resize(db.maps[i][:,::-1] if flip else db.maps[i],(128,128),interpolation=cv.INTER_NEAREST)
                  for i,flip in zip(q['rows'],q['mirror'])]
            diff=[float((grid!=a).mean()) for a in maps]
            anchor=db.fuse(dict(q,weights=[1.,0.,0.]))
            item=records[k]=dict(closest=round(min(diff),6),change=round(float((grid!=anchor).mean()),6))
            p=ps[int(k[:2])]
            if g=='natural':item['area']=round(float((grid==p['category']).mean()),6)
        out=results[m]=dict(rows=records,checked=checked)
        if records:
            for key in next(iter(records.values())):
                x=[r[key] for r in records.values()]
                out[key]=np.percentile(x,[0,25,50,75,100]).round(5).tolist()
                if key=='area':out['present']=sum(v>=.075 for v in x)
            out['identical']=sum(r['closest']==0 for r in records.values())
        print(g,m,len(records),out.get('present'),out.get('change'),flush=True)
    return results
if __name__=='__main__':save('audit',{g:run(g) for g in ('natural','fresh')})
