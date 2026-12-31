"""Account for errors common to all tested layout interventions. Evaluation only."""
from plan import read,save
from manifest import METHODS
from collections import Counter
def study(g):
    text=read('holdout' if g=='fresh' else g)
    plans=read(g+'_tableau')
    modes=METHODS[:-1]
    allscores=read(g+'_scores')
    ranks={(r['method'],r['key']):r['rank'] for r in allscores}
    test_ids={p['image'] for p in text if 'image' in p}
    sources=set()
    groups={}
    rows={}
    for k,v in sorted(plans.items()):
        p=text[int(k[:2])]
        layer=v['layers']
        props=[l for l in layer if 'figure' not in l]
        for q in props:
            sources.update(q['images'])
        if v['layout']:sources.update(r['source'] for r in v['layout']['neighbors'])
        good=[m for m in modes if ranks[m,k]==1]
        ref=ranks['reference',k]==1
        rows[k]=dict(prompt=p['text'],success=good,reference=ref,subjects=[l['kind'] for l in layer])
        for key in ['all',p.get('group','pairs'),'layout' if v['layout'] else 'unmoved','has_props' if props else ('people_only' if layer else 'empty')]:
            r=groups.setdefault(key,Counter())
            r['n']+=1;r['any']+=int(bool(good));r['every']+=int(len(good)==len(modes))
            r['none']+=int(not good);r['none_ref_hit']+=int(not good and ref);r['ref_hit']+=int(ref)
    return dict(groups=groups,visible_source_id_overlap=sorted(test_ids & sources),cases=rows)
if __name__=='__main__':
    summary={g:study(g) for g in ['natural','fresh']}
    save('difficulty',summary)
    for g,t in summary.items():print(g,t['groups'],t['visible_source_id_overlap'])
