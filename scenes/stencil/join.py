"""Validate raw PNG files and pairings, then build the evaluator manifests."""
from plan import *
def join(group):
    ps=read('holdout' if group=='fresh' else group)
    arms=['straight','stencil'] if group=='fresh' else ['straight','apart','flat','stencil']
    if group!='focus':arms+=['context','bare']
    data={m:read(group+'_'+m) for m in arms}
    rows=[json.loads(v) for v in Path('reference.jsonl' if group=='fresh' else group+'.jsonl').read_text().splitlines()]
    assert len(rows)==2*len(ps)
    H={m:{} for m in arms+['reference']}
    for i,r in enumerate(ps):
        assert i==r['index']
        for j,seed in enumerate(r['seeds']):
            k=f'{i:02d}-{j}'
            ref=rows[i*2+j]
            assert ref['index']==i and ref['seed']==seed
            for m,h in H.items():
                a=ref if m=='reference' else data[m][k]
                assert seed==a['seed']
                raw=Path(group,m,k+'.png').read_bytes()
                assert sha(raw)==a['sha'] and raw[16:24]==(1024).to_bytes(4,'big')*2
                h[k]=[a['sha'],0]
            p=data['stencil'][k]
            if group!='focus':
                ctx=data['context'][k]
                assert ctx['context']==data['bare'][k]['context']
                assert ctx['layers']==p['layers']
                blocked={v.get('source') for v in p['layers']}|{v.get('geometry') for v in p['layers']}
                blocked.update(i for v in p['layers'] for i in v.get('images',[]))
                assert not blocked.intersection(ctx['context']['images'])
            if not p['active']:
                assert all(d[k]['sha']==p['sha'] for m,d in data.items() if m not in ['context','bare'])
            else:
                a,b=p['layers']
                assert len(set([a['source'],*b['images']]))==3
                assert not ({a['geometry'],b['geometry']}&set([a['source'],*b['images']]))
                if 'apart' in arms:
                    q=data['apart'][k]
                    for t in ['scale','flip','setting','kind','tags']:assert q[t]==p[t]
                    clean=lambda z:[{k:v for k,v in l.items() if k!='rect'} for l in z['layers']]
                    assert clean(q)==clean(p)==clean(data['flat'][k])
                    if p['kind']=='side':assert q['sha']==p['sha']
    save(group+'_hashes',H)
    print(group,'verified',len(ps)*2*len(H))
if __name__=='__main__':
    for g in ['fresh','focus','natural']:join(g)
