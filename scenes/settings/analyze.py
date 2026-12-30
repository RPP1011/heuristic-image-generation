"""Regenerate summary from the recorded trial. Each bootstrap block contains both seeds."""
import numpy as np
from pathlib import Path
import tarfile,json

methods=['paper','palette','flat','scene','reference']
def interval(values):
    rng=np.random.default_rng(155)
    v=np.asarray(values)
    ci=np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5])
    return [float(v.mean()),*ci.tolist()]

def main():
    with tarfile.open('study.tgz') as ar:
        def lines(key):return [json.loads(x) for x in ar.extractfile(key)]
        scores=json.load(ar.extractfile('scores.json'))
        records=lines('traces.jsonl')
        ref=lines('reference_run.jsonl')
        digest={name:sha for sha,name in (s.decode().split() for s in ar.extractfile('hashes.txt'))}
    inputs=json.loads(Path('prompts.json').read_text())
    assert len(scores)==len(digest)==640 and len(records)==512 and len(ref)==128
    by={(r['method'],r['key']):r for r in scores}
    observed={(r['method'],r['key']):r for r in records}
    assert len(by)==640 and len(observed)==512
    groups={'places':(0,40),'open':(40,48),'val':(48,64),'all':(0,64)}
    keys=[f'{i:02d}-{j}' for i in range(64) for j in range(2)]
    def foreground(m,key):
        p=observed[m,key]['program'].copy()
        p.pop('setting',None)
        return p
    for key in keys:
        for m in methods[1:4]:assert foreground(m,key)==foreground('paper',key)
    clean=[]
    for i in range(20):
        a,b=inputs[i*2:i*2+2]
        assert a['seeds']==b['seeds']
        if all(digest[f'paper/{i*2:02d}-{j}.png']==digest[f'paper/{i*2+1:02d}-{j}.png'] for j in [0,1]):
            clean.append(i)
    print('identical foreground contrasts',clean)
    out=dict(identical_foreground_pairs=clean,unsupported=[i for i in range(64) if not foreground('paper',f'{i:02d}-0')['objects']])
    matched,first,sim={},{},{}
    for m in methods:
        def rows(lo,hi):return [by[m,k] for k in keys[lo*2:hi*2]]
        results={}
        for group,(lo,hi) in groups.items():
            s=rows(lo,hi)
            results[group]=dict(n=len(s),top1=sum(r['rank']==1 for r in s),
                                cosine=float(np.mean([r['align'] for r in s])),
                                aesthetic=float(np.mean([r['aesthetic'] for r in s])),
                                seed_distance=float(np.mean([r['seed_distance'] for r in s if 'seed_distance' in r])))
        def win(v):return .5 if abs(v)<1e-6 else float(v>0)
        pairs=np.array([[win(sum(by[m,f'{2*i+b:02d}-{j}']['margin'] for b in (0,1))) for j in [0,1]] for i in range(20)])
        matched[m]=pairs.mean(1)
        sim[m]=np.array([r['align'] for r in rows(0,64)])
        first[m]=np.array([int(r['rank']==1) for r in rows(0,64)])
        r=ref if m=='reference' else [r for r in records if r['method']==m]
        times=[x['seconds']*1000 if m=='reference' else x['ms'] for x in r]
        results.update(pair_wins=float(pairs.sum()),ties=int((pairs==.5).sum()),clean_wins=float(pairs[clean].sum()),
                       single_wins=sum(win(x['margin']) for x in rows(0,40)),per_pair=pairs.tolist(),
                       png_count=len(set(digest[m+'/'+k+'.png'] for k in keys)),
                       median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                       max_rss_mb=max((x['rss_kb']*1024 if m=='reference' else x['rss'])/1e6 for x in r))
        if m=='reference':results['gpu_mb']=max(x['peak_gpu'] for x in r)/1e6
        else:
            src=[k for x in r for o in x['program']['objects'] for k in o['ids']]
            results.update(source_uses=len(src),sources=len(set(src)))
        out[m]=results
        print(m, [results[g]['top1'] for g in groups],results['all'],{k:round(v,3) for k,v in results.items() if type(v) in (int,float)})
    out['gaps']={}
    for base in methods:
        if base=='scene':continue
        def blocks(metric):
            x=metric['scene']-metric[base]
            # equal-probability sampling of independent designs, ratio estimate
            numerator=np.r_[x[:80].reshape(20,4).sum(1),x[80:].reshape(24,2).sum(1)]
            den=np.repeat([4,2],[20,24])
            ix=np.random.default_rng(441).integers(0,44,(10000,44))
            return [x.mean(),*np.percentile(numerator[ix].sum(1)/den[ix].sum(1),[2.5,97.5]).tolist()]
        out['gaps'][base]=dict(pair=interval(matched['scene']-matched[base]),top1=blocks(first),cosine=blocks(sim))
    print(out['gaps'],out['unsupported'])
    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
