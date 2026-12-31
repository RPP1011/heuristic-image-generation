"""Partition failures by requested subject coverage, recognition and caption rank."""
from plan import read,save
from manifest import METHODS
from collections import Counter

def audit():
    out={}
    for g in ['natural','fresh']:
        ps=read('natural' if g=='natural' else 'holdout')
        plans=read(g+'_context')
        scores={(v['method'],v['key']):v for v in read(g+'_scores')}
        boxes=read(g+'_boxes')
        groups=out[g]={}
        for k,p in sorted(plans.items()):
            i=int(k[:2])
            q=ps[i]
            group=q.get('group','person' if 'person' in q.get('pair',[]) else 'props')
            by=groups.setdefault(group,{m:Counter() for m in METHODS})
            for m in METHODS:
                det=boxes.get(m+'/'+k)
                hit=scores[m,k]['rank']==1
                r=by[m]
                r['n']+=1
                r['hit']+=int(hit)
                if m!='reference':
                    r['empty']+=int(not p['layers'])
                    if not p['proposal']['named']:
                        r['no_literal_match']+=1
                        r['no_literal_hit']+=int(hit)
                        r['inferred_without_literal']+=int(bool(p['proposal']['added']))
                if det:
                    r['audited']+=1
                    if m!='reference':
                        r['planned']+=int(set(det)<={l['kind'] for l in p['layers']})
                    complete=min(t[0] for t in det.values())>=.5
                    r['complete' if complete else 'missing']+=1
                    r[('complete' if complete else 'missing')+('_hit' if hit else '_miss')]+=1
    save('errors',out)
    for g,groups in out.items():
        for n,x in groups.items():print(n,dict(x['atelier']))
if __name__=='__main__':audit()
