"""Recompute all reported comparisons from plain JSON, no model weights."""
from report import read,interval
from pathlib import Path
import json,numpy as np
def arrays():
    load=read
    ps=load('holdout')
    old=read('../motif/exclude')
    assert len(ps)==len({p['text'].lower() for p in ps})==96
    skip=set(old['text']);used=set(old['row']);imgs=set(old['image'])
    for p in read('../motif/holdout')+read('../motif/confirm/holdout'):
        skip.add(p['text'].lower());used.add(p.get('row'));imgs.add(p.get('image'))
    for i,p in enumerate(ps):
        assert i==p['index'] and p['text'].lower() not in skip
        assert (p['group']=='parti' and p['row'] not in used) if i<48 else (p['group']=='coco' and p['image'] not in imgs)
    H=load('fresh_hashes');T=load('fresh_time')
    S=load('fresh_scores');B=load('fresh_presence');Y=load('fresh_targets')
    plans={m:read(m+'_plans') for m in ['splice','words','stage']}
    N=read('neighbors')
    scores={(r['method'],r['key']):r for r in S}
    assert len(scores)==len(S)==len(H)*192 and len(B)==len(H)*len(Y)*2
    keys=[f'{i:02d}-{j}' for i in range(96) for j in range(2)]
    groups=np.repeat(np.arange(96),2)
    mask=np.array([k[:2] in Y for k in keys])
    instances=[int(k[:2]) for k in keys if k[:2] in Y for v in Y[k[:2]]['wanted']]
    assert len(H)==8
    info=dict(prompts=96,images=len(S),objects=len(instances),methods={},paired={},planning={})
    for name,P in plans.items():
        hit=0
        for k in keys:
            row=P[k]
            i,j=map(int,k.split('-'))
            assert row['text']==ps[i]['text'] and row['seed']==ps[i]['seeds'][j]
            if k[:2] in Y:
                names={z['kind'] for z in row['layers']}
                hit+=sum(v in names for v in Y[k[:2]]['wanted'].values())
        all_layers=[x for r in P.values() for x in r['layers']]
        assert all(len(set(x['images']))==2 and len(x['interface']['line'])==96 for x in all_layers)
        f=np.array([x['fraction'] for x in all_layers])
        info['planning'][name]=dict(planned=hit,layers=len(f),empty=sum(not v['layers'] for v in P.values()),
                fallback=sum(any(t['word'] is None for t in v['layers']) for v in P.values()),
                placement=sum('placement' in v for v in P.values()),translated=sum(bool(v['translations']) for v in P.values()),
                share=np.percentile(f,[0,10,50,90,100]).round(4).tolist(),balanced=int(((f>=.25)&(f<=.75)).sum()))
    data={}
    for m in sorted(H):
        assert sorted(H[m])==sorted(T[m])==keys
        a=[scores[m,k] for k in keys]
        tags=[m+'/'+k for k in keys]
        boxes=[B[t] for t in tags if t in B]
        assert len(boxes)==sum(mask)
        for k in keys:
            if k[:2] in Y:assert set(B[m+'/'+k])==set(Y[k[:2]]['wanted'].values())
        D=data[m]=dict(hit=np.array([r['rank']==1 for r in a],float),align=np.array([r['align'] for r in a]),
            aesthetic=np.array([r['aesthetic'] for r in a]),seed=np.repeat([r['seed_distance'] for r in a[::2]],2),
            detected=np.array([x>=.5 for row in boxes for x in row.values()],float),
            all_classes=np.array([min(row.values())>=.5 for row in boxes],float))
        t=np.array([T[m][k] for k in keys])
        row=info['methods'][m]=dict(hits=int(D['hit'].sum()),parti=int(D['hit'][:96].sum()),coco=int(D['hit'][96:].sum()),
            align=float(D['align'].mean()),aesthetic=float(D['aesthetic'].mean()),seed=float(D['seed'].mean()),
            detected=int(D['detected'].sum()),all_classes=[int(D['all_classes'].sum()),int(mask.sum())],
            multi=[sum(min(z.values())>=.5 for z in boxes if len(z)>1),sum(len(z)>1 for z in boxes)],
            unique=len(set(v[0] for v in H[m].values())),rss=int(t[:,1].max()),gpu=int(t[:,2].max()),
            ms=np.percentile(t[:,0],[50,95]).round(2).tolist())
        if tags[0] in N:
            row['nearest']=np.percentile([N[tag]['max'] for tag in tags],[50,95,100]).round(5).tolist()
        if m not in ('press','reference'):
            P=plans.get(m,plans['splice'])
            row['donor_nearest']=sum(N[tag]['nearest'] in [i for z in P[k]['layers'] for i in z['images'][:1 if m=='single' else 2]] for tag,k in zip(tags,keys))
        for field,subset in [('noun',lambda k:bool(plans['words'][k]['translations'])),('layout',lambda k:'placement' in plans['stage'][k]),
                             ('subject',lambda k:len(plans['splice'][k]['layers'])>0)]:
            sel=[k for k in keys if subset(k)]
            row[field]=[sum(scores[m,k]['rank']==1 for k in sel),len(sel)]
        print(m,row['hits'],row['parti'],row['coco'],row['detected'],row['multi'],round(row['aesthetic'],3),row['ms'],row.get('nearest'))
    pairs=[('splice',m) for m in ['press','single','blend','straight','reference']]+[('words','splice'),('stage','words'),('stage','splice'),('stage','reference')]
    for first,second in pairs:
        change=info['paired'][first+'_minus_'+second]={}
        for key,A in data[first].items():
            d=A-data[second][key]
            grouping=instances if key=='detected' else groups[mask] if key=='all_classes' else groups
            change[key]=interval(d,grouping,key not in ['all_classes','detected'])
            if key=='hit':
                change['wins_ties_losses']=[int((d==v).sum()) for v in [1,0,-1]]
                change['parti']=interval(d[:96],groups[:96])
                change['coco']=interval(d[96:],groups[96:])
    return info
if __name__=='__main__':
    data=arrays()
    print(data['planning'])
    Path('results.json').write_text(json.dumps(data,indent=2)+'\n')
    print('VERIFIED')
