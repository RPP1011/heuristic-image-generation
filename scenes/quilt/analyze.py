"""Summarize closed and open captions, appearance reuse and object detection."""
from pathlib import Path
import json,tarfile
import numpy as np
METHODS=['photo','nearest','mean','strips','quilt','foreign','average','scale','reference']

def ci(a):
    arr=np.asarray(a)
    rng=np.random.default_rng(533)
    ids=rng.integers(len(arr),size=(10000,len(arr)))
    return [float(arr.mean()),*np.percentile(arr[ids].mean(1),[2.5,97.5]).tolist()]

def main():
    from build import packed
    with packed('archive') as ar:
        def get(n):return json.load(ar.extractfile(n))
        rows=[json.loads(x) for x in ar.extractfile('traces.jsonl')]
        scores=get('scores.json')
        detections=get('detections.json')
        ref=[json.loads(x) for x in ar.extractfile('reference_run.jsonl')]
        digest={name:h for h,name in (line.decode().split() for line in ar.extractfile('hashes.txt'))}
    prompts=json.loads(Path('prompts.json').read_text())
    assert len(detections)==len(digest)==len(scores)==1152 and len(rows)==1024
    by={(r['method'],r['key']):r['program'] for r in rows}
    scores={(s['method'],s['key']):s for s in scores}
    keys=[f'{i:02d}-{j}' for i in range(64) for j in [0,1]]
    for k in keys:
        for m in METHODS[:-1]:
            assert by[m,k]['setting']==by['foreign',k]['setting']
            if m!='foreign':
                a,b=by['foreign',k]['objects'],by[m,k]['objects']
                for field in ['box','name','pose','key','form','initialBox']:
                    assert [o.get(field) for o in a]==[o.get(field) for o in b]
    groups={'subject':(0,80),'multiple':(80,96),'natural':(96,128),'all':(0,128)}
    out,accuracy,success={}, {}, {}
    for m in METHODS:
        sc=[scores[m,k] for k in keys]
        accuracy[m]=np.array([float(s['rank']==1) for s in sc])
        d=[detections[m+'/'+k] for k in keys]
        def found(t):
            return np.array([float(all(d[k].get(c,[0])[0]>=t for c in prompts[k//2]['expected'])) for k in range(96)])
        success[m]=found(.5)
        def win(v):return .5 if abs(v)<1e-6 else float(v>0)
        pair=sum(win(sc[4*i+j]['margin']+sc[4*i+j+2]['margin']) for i in range(20) for j in (0,1))
        r=dict(pair_assignment=pair,vs_alternative=sum(win(s['margin']) for s in sc[:80]),
               false_alternative=sum(d[i].get(prompts[(i//2)^1]['expected'][0],[0])[0]>=.5 for i in range(80)),
               joint_top1_detected=int((accuracy[m][:96]*success[m]).sum()),
               detected={str(t):[int(found(t)[:80].sum()),int(found(t)[80:].sum())] for t in [.3,.5,.7]},
               unique=len({digest[m+'/'+k+'.png'] for k in keys}))
        for name,(lo,hi) in groups.items():
            subset=sc[lo:hi]
            r[name]=dict(n=hi-lo,top1=int(accuracy[m][lo:hi].sum()),
                         cosine=np.mean([s['align'] for s in subset]),
                         aesthetic=np.mean([s['aesthetic'] for s in subset]),
                         seed_distance=np.mean([s['seed_distance'] for s in subset if 'seed_distance' in s]))
        tm=np.array([[r['seconds']*1000,r['rss_kb']*1024,r['peak_gpu']] for r in ref] if m=='reference'
                    else [[r['ms'],r['rss'],0] for r in rows if r['method']==m])
        assert len(tm)==128
        r['timing']=dict(median_ms=np.median(tm[:,0]),p95_ms=np.percentile(tm[:,0],95),
                         host_mb=float(tm[:,1].max()/1e6),gpu_mb=float(tm[:,2].max()/1e6) if m=='reference' else None)
        if m!='reference':
            props=[o for k in keys for o in by[m,k]['objects'] if not o.get('pose')]
            ids=[i for o in props for i in o['quilt']['ids']]
            if m!='scale':assert all(abs(sum(o['quilt']['shares'])-1)<1e-5 for o in props)
            if m in ('foreign','average','scale'):
                assert all(len(set(o['ids']))==4 and o['quilt']['anchor'] not in o['quilt']['ids'] for o in props)
            r['timing'].update({k:np.percentile([p[k] for p in rows if p['method']==m],[50,95]).tolist()
                                for k in ('png_ms','transfer_ms')})
            r.update(prop_count=len(props),unique_ids=len(set(ids)),source_uses=len(ids))
            r.update(median_source_iou=np.median([o['form']['source_iou'] for o in props]),
                     median_max_share=np.median([max(o['quilt']['shares']) for o in props]) if m!='scale' else None)
        out[m]=r
        print(m,r['detected']['0.5'],r['joint_top1_detected'],[r[g]['top1'] for g in groups],
              'pair',r['pair_assignment'],'times',r['timing']['median_ms'])
    out['contrasts']={}
    for left,right in [('foreign','photo'),('foreign','nearest'),('foreign','reference'),('quilt','photo'),
                       ('quilt','mean'),('quilt','strips'),('quilt','foreign'),('quilt','reference'),
                       ('scale','foreign'),('scale','average'),('scale','nearest'),('scale','reference')]:
        out['contrasts'][left+'-'+right]=dict(
            subject_detection=ci((success[left]-success[right])[:80].reshape(20,4).mean(1)),
            subject_top1=ci((accuracy[left]-accuracy[right])[:80].reshape(20,4).mean(1)),
            natural_top1=ci((accuracy[left]-accuracy[right])[96:].reshape(16,2).mean(1)))

    Path('report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
