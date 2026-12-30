"""Reconstruct summary metrics from raw traces, detector outputs and image scores."""
from collections import Counter
import json
from pathlib import Path
import tarfile
import numpy as np

methods=['plan','blind','action','distinct','contact','reference']

def interval(values):
    v=np.asarray(values)
    rng=np.random.default_rng(231)
    q=np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5])
    return dict(mean=float(v.mean()),ci=q.tolist())

def analyze():
    with tarfile.open('results.tgz') as f:
        def lines(name):return [json.loads(x) for x in f.extractfile(name)]
        scores=json.load(f.extractfile('scores.json'))
        contacts=json.load(f.extractfile('contacts.json'))
        traces=lines('traces.jsonl')
        ref=lines('reference_run.jsonl')
        hashes={path:sha for sha,path in (s.decode().split() for s in f.extractfile('hashes.txt'))}
    assert len(scores)==len(contacts)==len(hashes)==672 and len(traces)==560 and len(ref)==112
    by={(r['method'],r['key']):r for r in scores}
    det={(r['method'],r['key']):r for r in contacts}
    prompts=json.loads(Path('prompts.json').read_text())
    out,matched={},{}
    for m in methods:
        rows=[r for r in scores if r['method']==m]
        records=ref if m=='reference' else [r for r in traces if r['method']==m]
        times=[r['seconds']*1000 if 'seconds' in r else r['ms'] for r in records]
        keys=[r['key'] for r in rows]
        def mean(key):return float(np.mean([r[key] for r in rows if key in r]))
        def contact(key,threshold=.06):
            r=det[m,key]
            return bool(r['person']>=.5 and r['obj']>=.5 and r['distance'] is not None and r['distance']<=threshold)
        def group(lo,hi):
            subset=[r for r in rows if lo<=int(r['key'][:2])<hi]
            return dict(n=len(subset),top1=sum(r['rank']==1 for r in subset),
                        alignment=float(np.mean([r['align'] for r in subset])))
        def count(lo,hi,threshold=.06):
            ks=[k for k in keys if lo<=int(k[:2])<hi and int(k[:2])%2==lo%2]
            return dict(n=len(ks),both=sum(min(det[m,k]['person'],det[m,k]['obj'])>=.5 for k in ks),
                        close=sum(contact(k,threshold) for k in ks))
        # Assign two renders to their two captions. Give a tie half credit.
        pairs=[]
        for i in range(20):
            s=[]
            assert prompts[2*i]['seeds']==prompts[2*i+1]['seeds']
            for j in range(2):
                gap=sum(by[m,f'{k:02d}-{j}']['margin'] for k in [2*i,2*i+1])
                s.append(.5 if abs(gap)<1e-6 else float(gap>0))
            pairs.append(s)
        matched[m]=np.mean(pairs,axis=1)
        files=[hashes[m+'/'+k+'.png'] for k in keys]
        info=dict(all=group(0,56),contrasts=group(0,40),captions=group(40,56),
            aesthetic=mean('aesthetic'),seed_distance=mean('seed_distance'),pair_distance=mean('pair_distance'),
            paired_scores=pairs,paired_correct=float(np.sum(pairs)),ties=int(np.sum(np.array(pairs)==.5)),
            paired_motion=float(np.sum(pairs[12:])),paired_accuracy=interval(matched[m]),
            person=sum(det[m,k]['person']>=.5 for k in keys),
            ride_or_sit=count(0,12),carry=count(12,24),
            sensitivity={str(t):[count(0,24,t),count(1,24,t)] for t in (.03,.06,.10)},
            unique_images=len(set(files)),ms_median=float(np.median(times)),ms_p95=float(np.percentile(times,95)),
            max_rss_mb=max(r['rss']/1e6 if 'rss' in r else r['rss_kb']*1024/1e6 for r in records))
        info['individual_correct']=sum(.5 if abs(r['margin'])<1e-6 else float(r['margin']>0)
                                       for r in rows if 'margin' in r)
        # No prop or relation change can reveal which caption was intended.
        subset=[24,26,28,34,36]
        info['solo_same_png']=sum(hashes[f'{m}/{i:02d}-{j}.png']==hashes[f'{m}/{i+1:02d}-{j}.png']
                                 for i in subset for j in range(2))
        info['solo_pairs']=sum(sum(pairs[i//2]) for i in subset)
        if m=='reference':
            info['peak_gpu_mb']=max(r['peak_gpu'] for r in ref)/1e6
        else:
            sources=Counter(k for r in records for o in r['program']['objects'] for k in o['ids'])
            poses=Counter((o['pose']['action'],o['pose']['mode']) for r in records for o in r['program']['objects'] if 'pose' in o)
            info.update(sources=len(sources),source_uses=sources.total(),poses=len(poses),pose_uses=poses.total())
        out[m]=info
        print(m,info['all']['top1'],info['captions']['top1'],info['paired_correct'],info['ties'],info['paired_motion'],
              info['person'],info['sensitivity']['0.06'],*[round(info[k],4) for k in ('aesthetic','seed_distance','ms_median','ms_p95','max_rss_mb')])
    out['paired_gaps']={a+'-'+b:interval(matched[a]-matched[b]) for a,b in
                        [('action','blind'),('distinct','action'),('contact','distinct'),('contact','plan'),('contact','reference')]}
    print(out['paired_gaps'])
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':analyze()
