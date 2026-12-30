"""Pair results by prompt and seed. Never infer scene success from render traces."""
import json
from pathlib import Path
import numpy as np


def load(name):
    rows = {}
    for line in Path(name+'.jsonl').read_text().splitlines():
        r = json.loads(line)
        path = Path(r['filename'])
        key = (int(path.parents[1].name), int(path.stem))
        assert key not in rows
        rows[key] = r
    return rows


def stats(x):
    return dict(n=len(x), passed=int(sum(x)), rate=float(np.mean(x)))


def compare(a, b):
    rng = np.random.default_rng(401)
    changes, results = [], {}
    for tag in sorted(set(r['tag'] for r in b.values())):
        keys = sorted(k for k, r in b.items() if r['tag'] == tag)
        assert all(a[k]['prompt'] == b[k]['prompt'] for k in keys)
        x, y = [np.array([int(store[k]['correct']) for k in keys]) for store in (a, b)]
        results[tag] = dict(A=stats(x), B=stats(y), gain=int(sum(x>y)), loss=int(sum(x<y)))
        changes.append(rng.choice(x-y, (5000, len(x))).mean(1))
    delta = np.mean(changes, 0)
    return dict(tasks=results, A=float(np.mean([r['A']['rate'] for r in results.values()])),
                B=float(np.mean([r['B']['rate'] for r in results.values()])),
                paired_interval=np.percentile(delta, [2.5, 97.5]).tolist())


def main():
    main, baseline, aggregate, fused = map(load, ('primary', 'control', 'aggregate', 'fused'))
    assert set(main) == {(i,j) for i in range(553) for j in range(4)}
    assert set(baseline) == {(i,0) for i in range(553)}
    assert set(aggregate) == set(fused) == {k for k in baseline if baseline[k]['tag']=='single_object'}
    tasks = {tag: stats([r['correct'] for r in main.values() if r['tag']==tag])
             for tag in sorted(set(r['tag'] for r in main.values()))}
    ids = []
    for i in range(553):
        traces = json.loads(Path(f'runs/primary/{i:05d}/trace.json').read_text())
        ids.append([tuple(o['sources'][0] for o in x['trace']) for x in traces])
    report = dict(primary=tasks, overall=float(np.mean([v['rate'] for v in tasks.values()])),
                  primary_vs_control=compare(main, baseline), fused_vs_aggregate=compare(fused, aggregate),
                  primary_vs_fused=compare(main, fused),
                  distinct_primary_donor_tuples_per_prompt=float(np.mean([len(set(g)) for g in ids])),
                  unique_primary_photos=len(set(i for g in ids for row in g for i in row)))
    print(json.dumps(report))
    Path('report.json').write_text(json.dumps(report, indent=2)+'\n')
    compact = []
    for (i,j), row in sorted(main.items()):
        compact.append(dict(index=i, seed=40931+4*i+j, prompt=row['prompt'], task=row['tag'],
                            correct=row['correct'], reason=row['reason'],
                            **{name: db[i,j]['correct'] for name, db in [
                                ('control',baseline), ('fused',fused), ('aggregate',aggregate)] if (i,j) in db}))
    Path('outcomes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in compact))


if __name__ == '__main__':
    main()
