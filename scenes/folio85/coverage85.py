"""Diagnose planned classes, visible categories and prompt retrieval for the same images."""
from plan import read,save
from ground import canonical
from manifest import METHODS

def audit(g):
    boxes=read(g+'_boxes')
    prompts=read('holdout' if g=='fresh' else g)
    records=read(g+'_scores')
    scores={(r['method'],r['key']):int(r['rank']==1) for r in records}
    keys=sorted(q['key'] for q in records if q['method']=='folio')
    modes=['ground','stage','cast','region','fitted','folio','reference']
    plans={m:read(g+'_'+m) for m in modes[:-1]}
    def types(m,k):
        return [canonical(l['kind']) for l in plans[m][k]['layers']]
    def change(k):
        return types('ground',k)!=types('cast',k)
    def actor(k):
        return any('figure' in l for l in plans['folio'][k]['layers'])
    def table(subset):
        result=dict(n=len(subset))
        for m in modes:
            hits=sum(scores[m,k] for k in subset)
            result[m]=dict(hits=hits)
            eligible=[k for k in subset if m+'/'+k in boxes]
            if not eligible:continue
            counts=dict(targets=0,planned=0,seen=0,planned_missing=0,unplanned_seen=0,frames=0,all_visible=0,all_planned=0)
            for k in eligible:
                found=boxes[m+'/'+k]
                requested=set(found)
                if g=='focus':requested={prompts[int(k[:2])]['subject']}
                seen={c for c in requested if found[c][0]>=.5}
                planned=set(types(m,k)) if m!='reference' else set()
                counts['frames']+=1
                counts['all_visible']+=int(seen==requested)
                counts['all_planned']+=int(requested<=planned)
                counts['targets']+=len(requested)
                counts['planned']+=len(requested&planned)
                counts['seen']+=len(seen)
                counts['planned_missing']+=len((requested&planned)-seen)
                counts['unplanned_seen']+=len(seen-planned)
            if m=='reference':
                for name in ['planned','planned_missing','unplanned_seen','all_planned']:counts.pop(name)
            result[m].update(counts)
        return result
    out={'all':table(keys)}
    if g=='fresh':
        for name,pred in [('actor',actor),('changed',change)]:
            for val in (True,False):
                out[name+'_'+str(int(val))]=table([k for k in keys if pred(k)==val])
    return out
if __name__=='__main__':
    report={g:audit(g) for g in ['focus','fresh','natural']}
    save('coverage85',report)
    print('COVERAGE')
