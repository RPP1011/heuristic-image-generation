"""Approximate clipping and lost contact in scene traces without evaluating new pixels."""
from build import packed
from prompts import manifest,TARGETS
import json,numpy as np

def main():
    ps=manifest()
    with packed('archive') as ar:
        traces=list(map(json.loads,ar.extractfile('traces.jsonl')))
        scores={(r['method'],r['key']):r for r in json.load(ar.extractfile('scores.json'))}
    for name in TARGETS:
        out=[]
        for r in traces:
            k=r['key']
            if r['method']!='scene' or ps[int(k[:-2])]['target']!=name:continue
            plan=r['program']
            obj=next(o for o in plan['objects'] if o['name']==name)
            pts=np.concatenate(obj['lines'])*obj['scale']+obj['xy']
            off=bool(((pts<0)|(pts>=1024)).any())
            span=np.ptp(pts,axis=0).max()
            correct=scores['scene',k]['noun_rank']==1
            out.append((off,span,correct,plan['selection']['name']==name))
        clipped,span,correct,primary=zip(*out)
        print(name,'cropped',sum(clipped),'median span',round(float(np.median(span))),
              'recognized',sum(correct),'primary',sum(primary))
if __name__=='__main__':main()
