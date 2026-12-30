"""Paired analysis of external image scores, held-out captions and plan errors."""
import argparse
from pathlib import Path
import json
import tarfile
from measures import spatial,group_interval
import numpy as np

METHODS=['legacy','flat','learned','rules','plan','reference']
def avg(values):
    x=list(values)
    return float(np.mean(x)) if x else None


def report(read):
    prompts=json.loads(Path('prompts.json').read_text())
    lines=lambda name:[json.loads(l) for l in read(name).splitlines()]
    binary=json.loads(read('detections.json'))
    ref=lines('reference_run.jsonl')
    traces={(r['method'],r['key']):r for r in lines('traces.jsonl')}
    scores={(r['method'],r['key']):r for r in json.loads(read('scores.json'))}
    assert len(prompts)==64 and len(ref)==128 and len(traces)==640
    keys=[(f"{p['index']:02d}-{j}",p,j) for p in prompts for j in (0,1)]
    expected={}
    matched=set()
    for idx,(k,p,j) in enumerate(keys):
        assert ref[idx]['seed']==p['seeds'][j] and ref[idx]['index']==p['index']
        assert ('reference',k) in scores
        if all((m,k) in scores for m in METHODS):matched.add(k)
        signatures=[]
        for m in METHODS[:-1]:
            trace=traces[m,k]
            assert trace['seed']==p['seeds'][j]
            assert (m,k) in scores if 'error' not in trace else (m,k) not in scores
            if m!='legacy':
                signatures.append([(o['label'],o['ids']) for o in trace.get('program',{}).get('objects',[])])
        assert all(x==signatures[0] for x in signatures)
        if p['index']<40:
            expected[k]=p['expected']
            assert all(m+'/'+k in binary for m in METHODS if (m,k) in scores)
    exact={}
    for k,p,j in keys[:80:2]:
        plan=traces['plan',k].get('program',{})
        nouns=plan.get('objects',[])
        triples=[[nouns[e['s']]['name'],e['r'],nouns[e['t']]['name']] for e in plan.get('links',[]) if e['term']!='default']
        exact[k]=dict(expected=p['expected'],triples=triples,exact=triples==[p['expected']] and len(nouns)==2)
    metrics={}
    # Only the first 32 prompts have a two-box scoring rule.
    detections={}
    for m in METHODS:
        for k,p,j in keys[:64]:
            detections[m,k]=spatial(binary.get(m+'/'+k,{}),expected[k])
    for m in METHODS:
        rows=[scores[m,k] for k,_,_ in keys if (m,k) in scores]
        shared=[scores[m,k] for k,_,_ in keys if k in matched]
        timing=[(ref[i]['seconds']*1000 if m=='reference' else traces[m,k]['ms'])
                for i,(k,p,j) in enumerate(keys) if k in matched]
        out=dict(rendered=len(rows),rank1=sum(r['rank']==1 for r in rows),
                 top1_open=sum(int(r['key'][:2])>=40 and r['rank']==1 for r in rows),
                 aesthetic=avg(r['aesthetic'] for r in shared),cosine=avg(r['align'] for r in shared),
                 seed_distance=avg(r['seed_distance'] for r in shared if 'seed_distance' in r),
                 median_p95_ms=np.percentile(timing[1:],[50,95]).tolist(),
                 peak_rss=max(r['rss_kb']*1024 for r in ref) if m=='reference' else max(r['rss'] for (mode,_),r in traces.items() if m==mode))
        out['by_task']={}
        for label,lo,hi in [('side',0,12),('contact',12,24),('action',24,32),('all',0,32)]:
            rec=[detections[m,k] for k,_,_ in keys[lo*2:hi*2]]
            both_sides=[all(v['passed'] for v in rec[i+j:i+j+4:2]) for i in range(0,len(rec),4) for j in range(2)]
            out['by_task'][label]=dict(n=len(rec),both=sum(d['both'] for d in rec),passed=sum(d['passed'] for d in rec),
                                            paired_passes=sum(both_sides),paired_n=len(both_sides))
        out['by_threshold']={str(t):sum(spatial(binary.get(m+'/'+k,{}),expected[k],t)['passed'] for k,_,_ in keys[:64])
                              for t in [.2,.3,.5]}
        # Active/passive paraphrases are excluded from opposite-caption accuracy.
        valid=[r for r in rows if int(r['key'][:2])<36 and 'margin' in r]
        out['pair_win']=sum(r['margin']>1e-6 for r in valid)
        out['assignment']=dict(win=0,loss=0,tie=0,missing=0)
        for pair in range(18):
            for j in range(2):
                sides=[scores.get((m,f'{i:02d}-{j}'),{}) for i in [2*pair,2*pair+1]]
                if any('margin' not in s for s in sides):
                    out['assignment']['missing']+=1
                else:
                    d=sum(s['margin'] for s in sides)
                    out['assignment']['win' if d>1e-6 else 'loss' if d< -1e-6 else 'tie']+=1
        out['paraphrase_distance']=avg(r['pair_distance'] for r in rows if 36<=int(r['key'][:2])<40 and 'pair_distance' in r)
        metrics[m]=out
    gaps={}
    for baseline in ('legacy','flat','rules','learned','reference'):
        delta=np.array([int(detections['plan',k]['passed'])-int(detections[baseline,k]['passed']) for k,_,_ in keys[:64]])
        gaps[baseline]=dict(delta=float(delta.mean()),gain=int(sum(delta>0)),loss=int(sum(delta<0)),
                            interval=group_interval(delta.reshape(-1,4).mean(1)))
    return dict(metrics=metrics,matched=len(matched),geometric_delta=gaps,
                gpu_bytes=max(row['peak_gpu'] for row in ref),parse=exact,exact=sum(v['exact'] for v in exact.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    args=p.parse_args()
    if args.local:
        res=report(lambda name:Path(name).read_bytes())
    else:
        with tarfile.open('results.tgz') as f:
            res=report(lambda name:f.extractfile(name).read())
    Path('report.json').write_text(json.dumps(res,indent=1,allow_nan=False)+'\n')
    print(res['matched'],res['exact'],res['gpu_bytes'])
    for k,v in res['metrics'].items():
        print(k, v['by_task']['all'],v['by_threshold'],v['assignment'])
    print(res['geometric_delta'])
