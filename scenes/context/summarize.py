"""Paired summaries with the prompt as the resampling unit."""
from pathlib import Path
import json
import numpy as np


def read(name):
    return json.loads(Path(name+'.json').read_text())


def aggregate(rows):
    return dict(aesthetic=float(np.mean([x['aesthetic'] for x in rows])), alignment=float(np.mean([x['alignment'] for x in rows])),
                recall1=float(np.mean([x['rank']==1 for x in rows])),
                seed_distance=float(np.mean([x['seed_distance'] for x in rows if 'seed_distance' in x])))


def stats():
    scores = read('scores')
    info = read('prompts')
    run = read('run')
    methods = ['studio','matched','context','reference','sketch','texture']
    used = [r for r in run if 'reason' not in r]
    keys = {r['key'] for r in used}
    assert len(keys) == len(used) and len(run) == 96
    assert len(scores) == 96+5*len(keys)
    comparison = {'supported_prompts':len(keys)//2,'prompts':len(info),
                  'reference_all':aggregate([s for s in scores if s['method']=='reference'])}
    for group in ['all'] + sorted(set(p['group'] for p in info)):
        cases = [i for i,p in enumerate(info) if f'{i:02d}-0' in keys and (group=='all' or p['group']==group)]
        vals = {'prompts':len(cases)}
        if not cases:
            comparison[group] = vals
            continue
        arrays = {}
        for m in methods:
            rows = [s for s in scores if s['method']==m and int(s['key'][:2]) in cases]
            assert len(rows)==2*len(cases)
            vals[m] = aggregate(rows)
            arrays[m] = np.array([np.mean([s['alignment'] for s in rows if int(s['key'][:2])==i]) for i in cases])
            if group=='all' and m != 'studio':
                for kind in ('foreground','background'):
                    vals[m][kind+'_cosine'] = float(np.mean([s[kind] for s in rows]))
        for m in ('studio','matched','reference'):
            diff = arrays['context']-arrays[m]
            bootstrap = np.random.default_rng(43).choice(diff,(10000,len(cases))).mean(1)
            vals['context_minus_'+m] = dict(wins=int((diff>0).sum()),mean=float(diff.mean()),
                interval=np.percentile(bootstrap,[2.5,97.5]).tolist())
        for k in ('sketch','context'):
            diff = arrays['texture']-arrays[k]
            bootstrap = np.random.default_rng(43).choice(diff,(10000,len(cases))).mean(1)
            vals['texture_minus_'+k] = dict(wins=int((diff>0).sum()),mean=float(diff.mean()),
                interval=np.percentile(bootstrap,[2.5,97.5]).tolist())
        comparison[group] = vals
    refs = [json.loads(line) for line in Path('reference_run.jsonl').read_text().splitlines()]
    assert len(refs) == 96
    for tag, series in [('context',used),('reference',[x for x in refs if f"{x['index']:02d}-0" in keys])]:
        comparison[tag+'_cost'] = dict(
            median_p95_ms=np.percentile([x['seconds']*1000 for x in series[1:]],[50,95]).tolist(),
            max_rss_mib=max(x['rss_kb'] for x in series)/1024,
            max_allocated_gpu_mib=max(x.get('peak_gpu',0) for x in series)/2**20)
    traces = [r['trace'] for r in used]
    comparison['mean_foreground_coverage'] = float(np.mean([sum(o['fraction'] for o in t['layers']) for t in traces]))
    comparison['mean_background_split'] = np.mean([t['background'] for t in traces], axis=0).tolist()
    Path('summary.json').write_text(json.dumps(comparison,indent=2)+'\n')
    print(comparison['all'])
    print(comparison['context_cost'],comparison['reference_cost'])


if __name__ == '__main__':
    stats()
