"""Joint-to-curve distances in actor coordinates. No access to reference images.
Explicit evaluation targets are independent of the learned contact preferences.
"""
from pathlib import Path
import cv2,json,numpy as np
from build import packed,read
from prompts import manifest,TARGETS
GROUPS={'wrist':[5,6],'ankle':[11,12],'hip':[7,8]}
EXPECTED={'umbrella':'wrist','baseball bat':'wrist','tennis racket':'wrist','skateboard':'ankle','bicycle':'wrist','bench':'hip'}

def recover(o,arcs):
    paths=[]
    for op in o['ops']:
        a=np.array(op['from'])
        line=[a]
        for item in op['arcs']:
            b=np.array(item['to'])
            dx,dy=b-a
            controls=np.array(arcs[item['bend']] if item['bend']>=0 else [.25,0,.5,0,.75,0]).reshape(-1,2)@np.array([[dx,dy],[-dy,dx]])+a
            for h,k in zip(controls,[*controls[1:],b]):
                end=(h+k)/2
                start=line[-1]
                line.extend((1-t)**2*start+2*t*(1-t)*h+t*t*end for t in [.25,.5,.75,1.])
            line.append(b)
            a=b
        paths.append(np.stack(line))
    return paths


def main():
    cv2.setNumThreads(1)
    arcs=read('base')['arcs']
    with packed('archive') as a:
        rows=list(map(json.loads,a.extractfile('traces.jsonl')))
    data=manifest()
    out=[]
    for r in rows:
        p=data[int(r['key'][:-2])]
        name=p['target']
        if not name:continue
        plan=r['program']
        actor=next((o for o in plan['objects'] if o['kind']=='actor'),None)
        props=[o for o in plan['objects'] if o['name']==name or
               name=='tennis racket' and o['name']=='tennis racquet']
        record=dict(method=r['method'],key=r['key'],target=name,expected=EXPECTED[name],found=False,
                    passed=False,all_contacts=False)
        if actor and props:
            prop=props[0]
            # Convert screen space back to the same units for every camera crop.
            def paths():
                if prop.get('lines'):return [np.array(q,float) for q in prop['lines']]
                if prop.get('shapes'):
                    return [np.array([*q,q[0]],float) for q in prop['shapes']]
                return recover(prop,arcs)
            lines=[((line-prop['center'])*prop['scale']+prop['xy']-actor['xy'])/actor['scale']+actor['center']
                   for line in paths() if len(line)>1]
            if lines:
                a=np.concatenate([l[:-1] for l in lines])
                b=np.concatenate([l[1:] for l in lines])
                def dist(j):
                    delta=b-a
                    q=((j-a)*delta).sum(1)/np.maximum((delta**2).sum(1),1e-8)
                    xy=a+np.clip(q,0,1)[:,None]*delta
                    return np.linalg.norm(xy-j,axis=1).min()
                gaps={k:round(float(min(dist(actor['joints'][i]) for i in ids)),4) for k,ids in GROUPS.items()}
                ok=gaps[EXPECTED[name]]<=10
                record.update(found=True,gaps=gaps,passed=ok,
                    all_contacts=ok and (name!='bicycle' or max(gaps.values())<=10))
        out.append(record)
    assert len(out)==480
    for m in ['snap','flat','detail','align','scene']:
        s=[q for q in out if q['method']==m]
        print(m,len(s),sum(q['found'] for q in s),sum(q['passed'] for q in s))
    Path('geometry.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
