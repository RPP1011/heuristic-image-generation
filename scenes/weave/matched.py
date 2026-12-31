"""Paired comparison with resolution, color strength and texture donors held fixed."""
from report import read,interval
from pathlib import Path
import json,numpy as np
def main():
    keys=[f'{i:02d}-{j}' for i in range(96) for j in range(2)]
    K=read('extra/cut_trace')
    V=read('solo/solo_trace')
    Y=read('fresh_targets')
    g=np.repeat(np.arange(96),2)
    mask=np.array([k[:2] in Y for k in keys])
    instances=[int(k[:2]) for k in keys if k[:2] in Y for _ in Y[k[:2]]['wanted']]
    data={}
    out={}
    for k in keys:
        t=K[k]['levels'][0]
        assert V[k]['ids']==K[k]['ids']
        assert V[k]['anchor']==min(t['left'],t['right'])
        assert V[k]['textures']==t['textures']
        assert [s['size'] for s in V[k]['levels']]==[s['size'] for s in K[k]['levels'][1:]]==[512,1024]
    for m,prefix in [('cut','extra/'),('solo','solo/')]:
        H=read(prefix+'fresh_hashes')[m]
        S={s['key']:s for s in read(prefix+'fresh_scores')}
        B=read(prefix+'fresh_presence')
        R=read(prefix+'neighbors')
        T=read(m+'_timing')
        assert sorted(S)==keys==sorted(H)==sorted(T)
        for k in keys:
            if k[:2] in Y:assert set(B[m+'/'+k])==set(Y[k[:2]]['wanted'].values())
        classes=[B[m+'/'+k] for k in keys if k[:2] in Y]
        v=data[m]=dict(caption=np.array([S[k]['rank']==1 for k in keys],float),
            align=np.array([S[k]['align'] for k in keys]),aesthetic=np.array([S[k]['aesthetic'] for k in keys]),
            diversity=np.repeat([S[k]['seed_distance'] for k in keys[::2]],2),
            nearest=np.array([R[m+'/'+k]['max'] for k in keys]),
            detected=np.array([s>=.5 for b in classes for s in b.values()],float),
            all_classes=np.array([min(b.values())>=.5 for b in classes],float))
        tm=np.array(list(T.values()))
        out[m]={k:round(float(vv.mean()),6) for k,vv in v.items()}
        out[m].update(hits=int(v['caption'].sum()),parti=int(v['caption'][:96].sum()),coco=int(v['caption'][96:].sum()),
            objects=int(v['detected'].sum()),all=int(v['all_classes'].sum()),
            multi=int(sum(min(b.values())>=.5 for b in classes if len(b)>1)),
            ms=np.percentile(tm[:,0],[50,95]).round(2).tolist(),rss=int(tm[:,1].max()))
    out['cut_minus_solo']={k:interval(x-data['solo'][k],instances if k=='detected' else g[mask] if k=='all_classes' else g,len(x)==192) for k,x in data['cut'].items()}
    Path('matched.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
    print('VERIFIED')
if __name__=='__main__':main()
