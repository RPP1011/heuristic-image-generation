"""Recompute the full report without model inference. The unit of resampling is a prompt or a pair."""
import sys
import json
import tarfile
import argparse
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'vector'))
from audit import paired,parse


def avg(seq):
    vals=list(seq)
    return float(np.mean(vals)) if vals else None


def ci(values):
    x=np.asarray(values)
    rng=np.random.default_rng(12718)
    return np.percentile(rng.choice(x,(10000,len(x))).mean(1),[2.5,97.5]).tolist()


def geneval(read):
    with tarfile.open('../vector/metrics.tgz') as archive:
        original=parse(archive.extractfile('all.jsonl').read())
        four=parse(archive.extractfile('single.jsonl').read())
        program=json.load(archive.extractfile('all_draws.json'))
    with tarfile.open('../scores.tgz') as archive:
        photo=parse(archive.extractfile('primary.jsonl').read())
    streams={}
    for k in ('predict','full_coded','coded','scramble','coarse','repeat'):
        streams[k]=parse(read(k+'.jsonl'))
        draws=json.loads(read(k+'_draws.json'))
        assert len(draws)==len(streams[k])
        for r in draws:
            i=r['i']
            j=r['seed']-40931-4*i
            assert (i,j) in streams[k]
            if j==0:
                assert program[i]['program']==r['program']
    p,c=streams['predict'],streams['full_coded']
    assert set(p)==set(c)==set(original)=={(i,0) for i in range(553)}
    keys={(i,0) for i in range(80)}
    assert all(set(streams[name])==keys for name in ('coded','scramble','coarse'))
    assert all(streams['coded'][k]['correct']==c[k]['correct'] for k in keys)
    p4={k:p[k] for k in keys}|streams['repeat']
    assert set(p4)==set(four)=={(i,j) for i in range(80) for j in range(4)}
    return dict(predict_vector=paired(p,original),coded_vector=paired(c,original),
                coded_predict=paired(c,p),coded_blend=paired(c,{k:photo[k] for k in c}),
                predict_coarse=paired(p,streams['coarse']),coded_coarse=paired(c,streams['coarse']),
                coded_rotate=paired(c,streams['scramble']),four_predict_vector=paired(p4,four))


def captions(read):
    prompts=json.loads(Path('prompts.json').read_text())
    rows=json.loads(read('caption_draws.json'))
    scores=json.loads(read('caption_scores.json'))
    ref=[json.loads(line) for line in read('reference_run.jsonl').splitlines()]
    assert len(rows)==len(ref)==64
    for k,row in enumerate(rows):
        assert row['seed']==ref[k]['seed']==prompts[k//2]['seeds'][k%2]
        assert row['key']==f'{k//2:02d}-{k%2}'
    ok={r['key'] for r in rows if 'error' not in r}
    assert all((r['key'][:3]+'0' in ok)==(r['key'][:3]+'1' in ok) for r in rows)
    dd={(r['key'],r['method']):r for r in scores}
    assert len(scores)==len(dd)==64+4*len(ok)
    groups={p['index']:p['group'] for p in prompts}
    counts={}
    for g in ('paired','open','val'):
        relevant=[r for r in rows if groups[int(r['key'][:2])]==g and r['key'].endswith('0')]
        counts[g]=dict(prompts=len(relevant),strict=sum(bool(r.get('strict')) for r in relevant),
                       supported=sum('error' not in r for r in relevant))
    out={}
    for mode in ('vector','coarse','predict','coded','reference'):
        all_rows=[r for r in scores if r['method']==mode]
        matched=[r for r in all_rows if r['key'] in ok]
        assert len(matched)==len(ok)
        metrics={k:avg(r[k] for r in matched if k in r) for k in
                 ['alignment','aesthetic','nearest','source_max','source_first','distance']}
        metrics['matched_top1']=sum(r['rank']==1 for r in matched)
        metrics['all_top1']=sum(r['rank']==1 for r in all_rows)
        metrics['all_pair_wins']=sum(r.get('margin',0)>0 for r in all_rows)
        metrics['matched_pair_wins']=sum(r.get('margin',0)>0 for r in matched)
        metrics['matched_pair_n']=sum('margin' in r for r in matched)
        metrics['wins_by_group']={g:sum(r['rank']==1 for r in all_rows if groups[int(r['key'][:2])]==g)
                                  for g in counts}
        times=[ref[i]['seconds']*1000 if mode=='reference' else r['ms'][mode]
               for i,r in enumerate(rows) if r['key'] in ok]
        metrics['median_p95_ms']=np.percentile(times[1:],[50,95]).tolist()
        out[mode]=metrics
    # Pair the two seeds, and cluster both sides of each contrast together.
    gaps={}
    for a,b in [('predict','reference'),('coded','reference'),('coded','predict'),('predict','coarse')]:
        gaps[a+'_'+b]={}
        for measure in ['aesthetic','alignment','top1']:
            changes={}
            for r in rows:
                k=r['key']
                if k not in ok and measure!='top1':
                    continue
                i=int(k[:2])
                cluster=i//2 if i<12 else i
                def value(m):
                    if measure=='top1':
                        return int(dd.get((k,m),{}).get('rank')==1)
                    return dd[k,m][measure]
                changes.setdefault(cluster,[]).append(value(a)-value(b))
            sums=np.array([sum(x) for x in changes.values()])
            sizes=np.array([len(x) for x in changes.values()])
            pick=np.random.default_rng(8713).integers(len(sums),size=(10000,len(sums)))
            delta=sums[pick].sum(1)/sizes[pick].sum(1)
            gaps[a+'_'+b][measure]=dict(mean=float(sums.sum()/sizes.sum()),
                                         interval=np.percentile(delta,[2.5,97.5]).tolist())
    return dict(coverage=counts,matched_draws=len(ok),metrics=out,gaps=gaps,
                sprint_gpu=max(r['peak_gpu'] for r in ref),sprint_rss_kb=max(r['rss_kb'] for r in ref),
                cpu_rss=json.loads(read('memory.json'))['peak'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args=parser.parse_args()
    if args.local:
        read=lambda k:Path(k).read_bytes()
    else:
        ar=tarfile.open('results.tgz')
        read=lambda k:ar.extractfile(k).read()
    rows=json.loads(read('reuse.json'))
    summaries={m:{f:float(np.median([r[m][f] for r in rows])) for f in ('corr','rms','mae')}
               for m in ('coarse','predict','coded','scramble')}
    out=dict(geneval=geneval(read),captions=captions(read),reuse=summaries,n=len(rows))
    Path('report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for k,r in out['geneval'].items():
        print(k,r['A'],r['B'],r['interval'])
    print(out['captions']['coverage'])
    for k,m in out['captions']['metrics'].items():
        print(k,m)


if __name__=='__main__':
    main()
