"""Recompute all estimates from archived measurements, with no GPU or image downloads."""
from report import read,interval
import json
import numpy as np
from pathlib import Path
def main():
    H=read('fresh_hashes')
    P=read('holdout')
    skip=read('exclude')
    assert len(P)==len({p['text'].lower() for p in P})==96
    for i,p in enumerate(P):
        assert i==p['index'] and p['text'].lower() not in skip['text']
        if i<48:assert p['row'] not in skip['row'] and p['group']=='parti'
        else:assert p['image'] not in skip['image'] and p['group']=='coco'
    T=read('fresh_time')
    S={(r['method'],r['key']):r for r in read('fresh_scores')}
    B=read('fresh_presence')
    sources=read('neighbors')
    local=read('audit')
    targets=read('fresh_targets')
    keys=[f'{i:02d}-{j}' for i in range(96) for j in range(2)]
    assert len(S)==len(sources)==len(local)==1536
    assert len(B)==len(H)*len(targets)*2
    traces={m:read(m+'_trace') for m in ['bag','weave','relay','small','guide','retrieval']}
    for k in keys:
        ids=traces['weave'][k]['ids']
        assert len(set(ids))==3
        assert all(t[k]['ids']==ids for m,t in traces.items() if m!='bag')
        if not traces['relay'][k]['levels'][0]['applied']:assert H['relay'][k]==H['weave'][k]
        if traces['bag'][k]['ids']==ids:assert H['weave'][k]==H['bag'][k]
    active=np.array([traces['relay'][k]['levels'][0]['applied'] for k in keys])
    groups=np.repeat(np.arange(96),2)
    mask=np.array([k[:2] in targets for k in keys])
    ms=np.array([len(targets[k[:2]]['wanted'])>1 for k in keys if k[:2] in targets])
    instances=[int(k[:2]) for k in keys if k[:2] in targets for _ in targets[k[:2]]['wanted']]
    same=np.array([traces['weave'][k]['ids'][0]==traces['weave'][k[:-1]+'0']['ids'][0] for k in keys[1::2]])
    summary=dict(renders=len(S),used=len(read('credits')),relay_active=int(active.sum()),same_source_seeds=int(same.sum()),
        same_anchor_bag=sum(traces['bag'][k]['ids'][0]==traces['weave'][k]['ids'][0] for k in keys),
        identical_bag=sum(H['weave'][k]==H['bag'][k] for k in keys),
        phrase_first=sum(s['phrase'][0]['image']!=s['bag'][0]['image'] for s in read('picks')),
        phrase_terms=sum(any(' ' in w for w in s['phrase'][0]['matches']) for s in read('picks')),
        methods={},change={})
    measures={}
    for m in sorted(H):
        r=[S[m,k] for k in keys]
        ks=[m+'/'+k for k in keys]
        checks=[B[z] for z in ks if z in B]
        assert len(checks)==mask.sum()
        for k in keys:
            if k[:2] in targets:assert set(B[m+'/'+k])==set(targets[k[:2]]['wanted'].values())
        v=measures[m]=dict(caption=np.array([x['rank']==1 for x in r],float),
            align=np.array([x['align'] for x in r]),aesthetic=np.array([x['aesthetic'] for x in r]),
            diversity=np.repeat([x['seed_distance'] for x in r[::2]],2),
            detected=np.array([s>=.5 for item in checks for s in item.values()],float),
            all_classes=np.array([min(item.values())>=.5 for item in checks],float),
            nearest=np.array([sources[z]['max'] for z in ks]),
            ssim=np.array([local[z]['ssim'] for z in ks]),
            blocks=np.array([local[z]['close']/256 for z in ks]))
        l=np.array([T[m][k] for k in keys])
        result=summary['methods'][m]=dict(caption=int(v['caption'].sum()),parti=int(v['caption'][:96].sum()),coco=int(v['caption'][96:].sum()),
            align=v['align'].mean(),aesthetic=v['aesthetic'].mean(),diversity=v['diversity'].mean(),
            seed_same=v['diversity'][::2][same].mean(),seed_changed=v['diversity'][::2][~same].mean(),
            unique=len({h[0] for h in H[m].values()}),
            detected=[int(v['detected'].sum()),len(instances)],
            all_classes=[int(v['all_classes'].sum()),len(checks)],
            multi=[int(v['all_classes'][ms].sum()),int(ms.sum())],
            nearest=np.percentile(v['nearest'],[50,95,100]).round(5).tolist(),
            primary_first=sum(sources[z]['rank']==1 for z in ks),
            ssim=float(np.median(v['ssim'])),blocks=v['blocks'].mean(),
            ms=np.percentile(l[:,0],[50,95]).round(2).tolist(),rss=int(l[:,1].max()),gpu=int(l[:,2].max()))
        if m in ['weave','small','bag']:
            levels=[traces[m][k]['levels'] for k in keys]
            result['bands']=[dict(size=a[0]['size'],rms=float(np.mean([t['rms'] for t in a])),
                      share_a=float(np.mean([t['first']/t['patches'] for t in a]))) for a in zip(*levels)]
        print(m,*[round(result[x],4) for x in ['caption','parti','coco','align','aesthetic','diversity','primary_first','ssim','blocks']],result['detected'],result['multi'],result['ms'])
    for m in sorted(H):
        if m=='weave':continue
        change=summary['change']['weave_minus_'+m]={}
        for label,v in measures[m].items():
            g=instances if label=='detected' else groups[mask] if label=='all_classes' else groups
            delta=measures['weave'][label]-v
            change[label]=interval(delta,g,len(delta)==192)
            if label=='caption':
                change['parti']=interval(delta[:96],groups[:96])
                change['coco']=interval(delta[96:],groups[96:])
                change['wins_ties_losses']=[int(sum(delta==n)) for n in (1,0,-1)]
                if m=='relay':change['applied']=interval(delta[active],groups[active],True)
    Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('VERIFIED')
if __name__=='__main__':main()
