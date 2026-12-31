"""Check exact seed pairings and source controls, then make evaluator manifests."""
from contrast import *
import sys
from pathlib import Path
def join(g,batch):
    prompts=read('holdout' if g=='fresh' else g)
    methods=['reference'] if batch=='sprint' else ENGINES+['matched']
    if batch=='sprint':
        logs=[json.loads(r) for r in Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()]
        assert len(logs)==len(prompts)*2
        data={}
    else:
        data={m:read(g+'_'+m) for m in methods}
        assert all(len(d)==len(prompts)*2 for d in data.values())
    H={m:{} for m in methods}
    base={r['image'] for r in read('sources')+read('wardrobe')}
    extra={r['image'] for r in read('extra_sources')}
    for i,p in enumerate(prompts):
        assert p['index']==i and p.get('image') not in extra|base
        if g=='focus':
            assert prompts[i^1]['seeds']==prompts[i^2]['seeds']==p['seeds']
            assert p['target']==prompts[i^1]['target']!=prompts[i^2]['target']
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            for m in H:
                r=logs[2*i+j] if m=='reference' else data[m][k]
                assert r['seed']==seed
                if m=='reference':assert r['index']==i
                raw=Path(g,m,k+'.png').read_bytes()
                assert sha(raw)==r['sha'] and raw[16:24]==(1024).to_bytes(4,'big')*2
                H[m][k]=[r['sha'],0]
                if m=='reference':continue
                for layer in r['layers']:
                    if 'images' in layer:
                        assert len(set(layer['images']))==2
                        assert set(layer['images'])<=(extra if layer['kind'].startswith('region') else base)
            if data:
                def controls(m):
                    r=data[m][k]
                    return (r['setting'],r['links'],r['pose'],[{k:v for k,v in l.items() if k not in ('bands','ratio','fraction')} for l in r['layers']])
                assert controls('named')==controls('single')==controls('whole')
                assert controls('contrast')==controls('transfer')
                for m,n in [('named','whole'),('contrast','transfer')]:
                    a=data[m][k];b=data[n][k]
                    assert [l.get('ratio') for l in a['layers']]==[l.get('ratio') for l in b['layers']]
                    if a['pose'] or not a['layers']:assert a['sha']==b['sha']
                if g=='focus':
                    a,b=data['named'][k]['layers']
                    assert a['kind']=='region'+p['target'] and a['tone']==p['color']
                    assert b['kind']==p['anchor'] and a['x']<b['x']
    save(batch+'/'+g+'_hashes',H)
    print(g,batch,len(prompts)*2*len(H),'verified')
if __name__=='__main__':join(*sys.argv[1:])
