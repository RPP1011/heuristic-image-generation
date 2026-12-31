"""Validate paired seeds, identical foreground programs and hashes before evaluation."""
from plan import read,save,sha
from constellation import METHODS as generators
from pathlib import Path
import json
METHODS=generators+['reference']
def check(g):
    ps=read('holdout' if g=='fresh' else g)
    base=read(g+'_vista')
    context=read(g+'_context')
    h={}
    for m in METHODS:
        if m=='reference':
            lines=Path('reference.jsonl' if g=='fresh' else 'natural.jsonl').read_text().splitlines()
            rows={f'{i//2:02d}-{i%2}':json.loads(v) for i,v in enumerate(lines)}
        else:rows=read(g+'_'+m)
        assert len(rows)==2*len(ps)
        h[m]={}
        for i,q in enumerate(ps):
            for j,seed in enumerate(q['seeds']):
                k=f'{i:02d}-{j}';v=rows[k]
                assert v['seed']==seed
                if m=='reference':assert i==v['index']
                else:
                    assert v['field']==base[k]['field']
                    def identities(obj):
                        return [(l['kind'],l['images'],l['tone'],l['donors'],l.get('figure',{}).get('images')) for l in obj['layers']]
                    assert identities(v)==identities(base[k])
                    t=v['layout']
                    if not t:assert v['sha']==base[k]['sha']
                    else:
                        used={i for l in v['layers'] for i in l['images']+l.get('figure',{}).get('images',[])}
                        used.update(v['field'].get('images',[]))
                        for step in t['steps']:
                            assert step['image'] not in used
                            used.add(step['image'])
                        if m=='guard':
                            c=context[k]['layout']
                            assert t['proposed']==c['proposed'] and t['steps']==c['steps']
                        assert t['final']==[[l['x'],l['y'],l['extent']] for l in v['layers']]
                raw=Path(g,m,k+'.png').read_bytes()
                assert raw[16:24]==(1024).to_bytes(4,'big')*2 and sha(raw)==v['sha']
                h[m][k]=[v['sha'],0]
    save(g+'_hashes',h)
    print(g,len(h)*len(base),'VERIFIED',flush=True)
if __name__=='__main__':
    for g in ('natural','fresh'):check(g)
