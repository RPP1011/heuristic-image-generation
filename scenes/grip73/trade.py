"""Report the constrained visibility follow-up and separate recognition from geometry."""
from plan import read,save
from report import interval
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
import numpy as np,sys

def compare(g):
    fresh=g=='fresh'
    prompts=read('holdout' if fresh else 'natural')
    h=read('balanced/'+g+'_hashes')['balance']
    k=sorted(h)
    plans=read(g+'_grip')
    changes=read('balanced/'+g+'_changes')
    assert set(changes)=={a for a in k if plans[a]['grip']}
    old=read(g+'_hashes')['grip']
    changed=[a for a in k if h[a][0]!=old[a][0]]
    boxes={**read(g+'_boxes'),**read('balanced/'+g+'_boxes')}
    scores={(t['method'],t['key']):t for path in ['','balanced/'] for t in read(path+g+'_scores')}
    eligible=[a for a in k if 'grip/'+a in boxes]
    summaries={};signals={}
    for m in ['grip','balance']:
        v=signals[m]={}
        hit=np.array([int(scores[m,a]['rank']==1) for a in k])
        v['caption']=hit
        v['complete']=np.array([int(all(t[0]>=.5 for t in boxes[m+'/'+a].values())) for a in eligible])
        if not fresh:
            obs=read('balanced/observed' if m=='balance' else 'observed')
            v['near']=np.array([int(obs[m+'/'+a].get(prompts[int(a[:2])]['evidence']['role'],10)<=.29) for a in k])
            v['both']=np.array([int('scale' in obs[m+'/'+a]) for a in k])
        summaries[m]={f:int(x.sum()) for f,x in v.items()}
        summaries[m].update(affected_hits=sum(scores[m,a]['rank']==1 for a in changed),
          aesthetic=round(float(np.mean([scores[m,a]['aesthetic'] for a in k])),6),
          similarity=round(float(np.mean([scores[m,a]['align'] for a in k])),6))
    delta={f:interval(x-signals['grip'][f],np.array([int(a[:2]) for a in (eligible if f=='complete' else k)]),
                      not (fresh and f=='complete'),48 if fresh else 24) for f,x in signals['balance'].items()}
    proxy={s:np.mean([a[s] for a in changes.values()],0).round(6).tolist() for s in ['before','after']}
    return dict(n=len(k),applied=len(changes),changed=len(changed),switched=sum(v['side']!=plans[a]['grip']['side'] for a,v in changes.items()),
           metrics=summaries,delta=delta,proxy=proxy)
if __name__=='__main__':
    data={g:compare(g) for g in ['natural','fresh']}
    save('trade',data)
    print(data)
    if '--pack' in sys.argv:
        with ZipFile('balanced.zip','w') as z:
            for f in sorted(Path('balanced').glob('*.json')):
                if not f.is_symlink():z.writestr(ZipInfo(f.name),f.read_bytes(),compress_type=ZIP_DEFLATED)
