"""Geometric diagnostic on actual curved paths, independent of CLIP."""
from pathlib import Path
import cv2,numpy as np,json
from build import read,packed
from novelty import recover
def main():
    cv2.setNumThreads(1)
    arcs=read('base')['arcs']
    with packed('archive') as a:
        traces=list(map(json.loads,a.extractfile('traces.jsonl')))
    results={}
    for r in traces:
        if r['method'] not in ['fixed','contact','loose'] or int(r['key'][:2])>=72:continue
        body,*parts=r['program']['objects']
        stats=results.setdefault(r['method'],{})
        def lines(o):
            return [np.rint((p-o['center'])*o['scale']+o['xy']).astype('int32') for p in recover(o,arcs)]
        outline=np.zeros((1024,1024),np.uint8)
        width=r['program']['width']
        def paint(o):
            return cv2.polylines(np.zeros_like(outline),lines(o),False,255,max(1,round(width*o['scale'])))
        body_mask=paint(body)
        hull=cv2.convexHull(np.vstack(lines(body)))
        for o in parts:
            side=o['rule']['side']
            inside=side=='inside'
            if inside:
                result=cv2.pointPolygonTest(hull,tuple(o['xy']),False)>=0
            else:
                result=bool(np.any(paint(o)&body_mask))
            for key in [o['term'],'inside' if inside else 'exterior']:
                d=stats.setdefault(key,dict(total=0,passed=0))
                d['total']+=1
                d['passed']+=int(result)
    Path('geometry.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,v in results.items():print(k,v['exterior'])
if __name__=='__main__':main()
