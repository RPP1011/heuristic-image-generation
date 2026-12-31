"""Verify all submitted images, source IDs, seeds and exact inactive controls."""
from graft import *
import sys

def join(g):
    prompts=read('holdout' if g=='fresh' else g)
    logs=[json.loads(r) for r in Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()]
    assert len(logs)==len(prompts)*2
    methods={m:read(g+'_'+m) for m in ENGINES}
    assert all(len(d)==len(logs) for d in methods.values())
    H={m:{} for m in [*ENGINES,'reference']}
    extra={a['image'] for a in read('extra_sources')}
    base={a['image'] for a in read('sources')+read('wardrobe')}
    for i,p in enumerate(prompts):
        assert p['index']==i and p.get('image') not in extra|base
        if g=='focus':
            assert prompts[i^1]['seeds']==prompts[i^2]['seeds']==p['seeds']
            assert p['target']==prompts[i^1]['target']!=prompts[i^2]['target']
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            for m in H:
                r=logs[2*i+j] if m=='reference' else methods[m][k]
                assert r['seed']==seed
                if m=='reference':assert r['index']==i
                raw=Path(g,m,k+'.png').read_bytes()
                assert sha(raw)==r['sha'] and raw[16:24]==(1024).to_bytes(4,'big')*2
                H[m][k]=[r['sha'],0]
                if m=='reference':continue
                if not r['links']:assert r['sha']==methods['pivot'][k]['sha']
                for layer in r['layers']:
                    if layer['kind'].startswith('region'):
                        assert len(set(layer['images']))==2 and set(layer['images'])<=extra
                        assert min(layer['donors'])>=100000000
                    else:
                        assert set(layer.get('images',[]))<=base
            named=methods['named'][k];ctrl=methods['shuffled'][k]
            assert len(named['links'])==len(ctrl['links'])
            for x,y in zip(named['links'],ctrl['links']):
                assert x['span']==y['span'] and x['kind']!=y['kind']
            if g=='focus':
                assert named['layers'][0]['kind']=='region'+p['target']
                for m in ('named','shuffled'):
                    a,b=methods[m][k]['layers']
                    assert a['tone']==p['color'] and b['kind']==p['anchor'] and b['tone']=='gray'
                    assert a['x']<b['x']
    save(g+'_hashes',H)
    print(g,len(H)*len(logs),'VERIFIED')
if __name__=='__main__':join(sys.argv[1])
