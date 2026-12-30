"""Recompute the report from archived scores and traces. No GPU or training data."""
import argparse
import json
from pathlib import Path
import tarfile
import numpy as np


def data(path):
    if not use_archive:
        return Path(path).read_bytes()
    return study.extractfile(path).read()


def parse(lines):
    rows={}
    for line in lines.splitlines():
        r=json.loads(line)
        p=Path(r['filename'])
        key=int(p.parents[1].name),int(p.stem)
        assert key not in rows
        rows[key]=r
    return rows


def paired(a,b):
    rng=np.random.default_rng(5512)
    tasks={}
    deltas=[]
    for tag in sorted(set(v['tag'] for v in b.values())):
        keys=sorted(k for k,v in b.items() if v['tag']==tag)
        assert all(a[k]['prompt']==b[k]['prompt'] for k in keys)
        x,y=[np.array([int(s[k]['correct']) for k in keys]) for s in (a,b)]
        tasks[tag]=dict(n=len(keys),A=int(x.sum()),B=int(y.sum()),
                        gained=int((x>y).sum()),lost=int((x<y).sum()))
        # Every prompt has the same number of samples within a task.
        groups,counts=np.unique([k[0] for k in keys],return_counts=True)
        assert len(set(counts))==1
        change=(x-y).reshape(len(groups),-1).mean(axis=1)
        deltas.append(rng.choice(change,(10000,len(groups))).mean(axis=1))
    return dict(tasks=tasks,
                A=float(np.mean([v['A']/v['n'] for v in tasks.values()])),
                B=float(np.mean([v['B']/v['n'] for v in tasks.values()])),
                interval=np.percentile(np.mean(deltas,axis=0),[2.5,97.5]).tolist())


def percentiles(v):
    return np.percentile(v,[10,50,90]).tolist()


def compute():
    all_one,single,shape,intact,swapped=[parse(data(k+'.jsonl')) for k in
                                        ('all','single','shape','intact','swapped')]
    original=parse(data('original.jsonl'))
    assert set(original)==set(intact)
    with tarfile.open('../scores.tgz') as archive:
        blend,cutout,fused,aggregate=[parse(archive.extractfile(n+'.jsonl').read())
                                      for n in ('primary','control','fused','aggregate')]
    assert set(all_one)==set(cutout)=={(i,0) for i in range(553)}
    assert set(shape)==set(fused)==set(aggregate)=={(i,0) for i in range(80)}
    assert set(single)=={(i,j) for i in range(80) for j in range(4)}
    assert set(intact)==set(swapped)=={(i,j) for i in range(80) for j in range(2)}
    assert all(single[k]['correct']==all_one[k]['correct']==swapped[k]['correct'] for k in shape)
    pairs=json.loads(data('pairs_draws.json'))
    combos={(r['i'],r['label'],r['idx']):r['program'][0] for r in pairs}
    for row in json.loads(data('original_draws.json')):
        assert row['trace'][0]['sources']==combos[row['i'],'intact',row['idx']]['ids'][:1]
    for i in range(80):
        a,b=combos[i,'swapped',0]['ids']
        assert a!=b and combos[i,'swapped',1]['ids']==[b,a]
        assert combos[i,'intact',0]['ids']==[a,a] and combos[i,'intact',1]['ids']==[b,b]
    overlap=json.loads(data('overlap.json'))
    single_draws=json.loads(data('single_draws.json'))
    all_draws=json.loads(data('all_draws.json'))
    assert [(r['i'],r['seed']) for r in single_draws]==[(r['i'],r['seed']) for r in overlap]
    assert len(single_draws)==320 and len(all_draws)==553
    assert all(r['seed']==40931+4*i and r['i']==i for i,r in enumerate(all_draws))
    assert all(a['program']==b['program'] for a,b in zip(single_draws[::4],all_draws[:80]))
    mass=[r['program'][0]['partAMass'] for r in single_draws]
    result=dict(full_vs_cutout=paired(all_one,cutout),
                full_vs_blend=paired(all_one,{k:blend[k] for k in all_one}),
                single_vs_blend=paired(single,{k:blend[k] for k in single}),
                first_vs_flat=paired(single,shape),first_vs_fused=paired(single,fused),
                first_vs_aggregate=paired(single,aggregate),swapped_vs_intact=paired(swapped,intact),
                intact_vs_original=paired(intact,original),
                distinct_pairs_per_four=float(np.mean([len({tuple(v['program'][0]['ids'])
                    for v in single_draws[i:i+4]}) for i in range(0,320,4)])),
                smaller_fragment_mass=percentiles([min(x,1-x) for x in mass]),
                browser_ms=percentiles([r['ms'] for r in all_draws]))
    for name in ('vector','blend'):
        vals=[r[name]['best'] for r in overlap]
        result[name+'_overlap']=dict(best=percentiles(vals),exact=vals.count(1.),
             donor=percentiles([r[name]['donor'] for r in overlap]),
             other=percentiles([r[name]['other'] for r in overlap]),
             near=sum(x>=.95 for x in vals))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true',help='use local results instead of archive')
    use_archive=not parser.parse_args().local
    study=tarfile.open('metrics.tgz') if use_archive else None
    result=compute()
    Path('report.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result.items():
        print(k,[v['A'],v['B'],v['interval']] if isinstance(v,dict) and 'tasks' in v else v)
