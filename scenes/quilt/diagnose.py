"""Check horizontal relations in planned and detected boxes. Compare timed PNG replays."""
from pathlib import Path
import json
import numpy as np
from build import packed
from analyze import METHODS

def main():
    with packed('archive') as a:
        detections=json.load(a.extractfile('detections.json'))
        programs={r['key']:r['program'] for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='scale'}
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    prompts=json.loads(Path('prompts.json').read_text())
    replay={}
    for method,file in [('scale','export_ms.json'),('reference','reference_ms.json')]:
        t=json.loads(Path(file).read_text())
        assert len(t)==128 and set(t)=={k for k in hashes if k.startswith(method+'/')}
        replay[method]=dict(zip(['median_ms','p95_ms'],np.percentile(list(t.values()),[50,95]).tolist()))
    tests={}
    for p in prompts:
        if p['group']!='multiple':continue
        direction=next((s for s in ['left','right'] if 'to the '+s+' of' in p['text']),None)
        if not direction:continue
        first,second=p['expected']
        def check(x,y):
            if x is None or y is None:return 'missing'
            return 'correct' if (x-y)*(1 if direction=='right' else -1)>0 else 'wrong'
        for seed_index in (0,1):
            key=f"{p['index']:02d}-{seed_index}"
            centers={o['name']:o['box'][0]+o['box'][2]/2 for o in programs[key]['objects']}
            case=dict(direction=direction,plan=check(centers.get(first),centers.get(second)))
            for m in METHODS:
                boxes=detections[m+'/'+key]
                def center(label):
                    r=boxes.get(label)
                    return (r[1]+r[3])/2 if r and r[0]>=.5 else None
                case[m]=check(center(first),center(second))
            tests[key]=case
    assert len(tests)==6
    counts={m:{v:sum(r[m]==v for r in tests.values()) for v in ['correct','wrong','missing']} for m in ['plan']+METHODS}
    path=Path('diagnostics.json')
    path.write_text(json.dumps(dict(replay=replay,horizontal=counts,details=tests),indent=2)+'\n')
    print(replay,counts)
if __name__=='__main__':main()
