"""Paired differences on regional samples and independent versus coupled programs."""
from plan import read,save
from report import interval
from probe import arms
from pair import feature,score,box
from pathlib import Path
import numpy as np,sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
def compare(v,ids,cut=96):
    return {m:interval(v['coupled']-s,np.array(ids),True,cut) for m,s in v.items() if m!='coupled'}
methods=['whole','tessera']+arms
def isolated():
    d=read('probe/objects_scored')
    prev=read('objects_scored')
    for a,b in zip(d['rows'],prev['rows']):
        assert all(a[f]==b[f] for f in ('group','key','name','layer','ids'))
        assert all(a['scores'][m]==s for m,s in b['scores'].items())
    rows=[r for r in d['rows'] if r['category'] is not None]
    values={m:np.array([int(r['ranks'][m][0]==1) for r in rows]) for m in methods}
    recovery={m:np.array([int(r['scores'][m]['nearest'] in r['ids']) for r in rows]) for m in methods}
    ids=[int(r['key'][:2])+96*(r['group']=='natural') for r in rows]
    return dict(n=len(rows),hits={m:int(s.sum()) for m,s in values.items()},
        recovered={m:int(s.sum()) for m,s in recovery.items()},
        diff=compare(values,ids),reuse_diff=compare(recovery,ids))
def report(g):
    natural=g=='natural'
    prompts=read('natural' if natural else 'holdout')
    keys=sorted(read(g+'_tessera'))
    scores={(r['method'],r['key']):r for path in ('','empirical/') for r in read(path+g+'_scores')}
    boxes={**read(g+'_boxes'),**read('empirical/'+g+'_boxes')}
    eligible=[k for k in keys if 'tessera/'+k in boxes]
    xs={};out={}
    for m in methods:
        ss=[scores[m,k] for k in keys]
        a=xs[m]=dict(hit=np.array([int(r['rank']==1) for r in ss]),
            complete=np.array([int(all(x[0]>=.5 for x in boxes[m+'/'+k].values())) for k in eligible]))
        t=out[m]=dict(hits=int(sum(a['hit'])),complete=int(sum(a['complete'])),
            average=round(float(np.mean([r['align'] for r in ss])),6),
            aesthetic=round(float(np.mean([r['aesthetic'] for r in ss])),6),
            distance=round(float(np.mean([r['seed_distance'] for r in ss[::2]])),6))
        if natural:
            close=[]
            for k in keys:
                p=prompts[int(k[:2])];truth=feature(*map(box,p['boxes']))
                bb=[boxes[m+'/'+k][c] for c in p['pair']]
                close.append(int(min(h[0] for h in bb)>=.5 and score(feature(*(box(h[1],True) for h in bb)),truth)['close']))
            t['close']=sum(close)
            a['close']=np.array(close)
    diff={}
    for metric in xs['coupled']:
        ks=eligible if metric=='complete' else keys
        diff[metric]=compare({m:a[metric] for m,a in xs.items()},[int(k[:2]) for k in ks],24 if natural else 48)
    return dict(metrics=out,diff=diff)
if __name__=='__main__':
    a=isolated()
    print(a)
    if '--probe' in sys.argv:sys.exit()
    save('empirical_summary',dict(isolated=a,fresh=report('fresh'),natural=report('natural')))
    if '--pack' in sys.argv:
        with ZipFile('followup.zip','w') as z:
            for f in [Path('probe/objects_scored.json')]+sorted(Path('empirical').glob('*_*.json')):
                if not f.is_symlink():z.writestr(ZipInfo(str(f)),f.read_bytes(),compress_type=ZIP_DEFLATED)
