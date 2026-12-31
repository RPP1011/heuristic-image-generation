"""Aggregate full-resolution trials using offline records, without neural packages."""
from report import interval,read
from pathlib import Path
import json,numpy as np

def evaluate(g):
    ps=read('holdout' if g=='fresh' else g)
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in range(2)]
    hashes=read(g+'_hashes')
    logs=[json.loads(s) for s in Path('reference.jsonl' if g=='fresh' else g+'.jsonl').read_text().splitlines()]
    raw=read(g+'_scores')
    scores={(v['method'],v['key']):v for v in raw}
    assert len(scores)==len(raw)==len(keys)*len(hashes)
    assert len(logs)==len(keys)
    if g=='fresh':
        nearest=read('neighbors')
        presence=read('fresh_presence')
        targets=read('fresh_targets')
        indices=[k for k in keys if k[:2] in targets]
        assert len(indices)*len(hashes)==len(presence)
    if g=='focus':
        B=read('binding')
        assert len(B)==len(keys)*len(hashes)
    out=dict(prompts=len(ps),images=len(raw),methods={},paired={})
    data={}
    for m,hh in hashes.items():
        assert sorted(hh)==keys
        r=[scores[m,k] for k in keys]
        S=data[m]=dict(hit=np.array([x['rank']==1 for x in r],float),
                       aesthetic=np.array([x['aesthetic'] for x in r]),
                       alignment=np.array([x['align'] for x in r]),
                       diversity=np.repeat([x['seed_distance'] for x in r[::2]],2))
        row=out['methods'][m]=dict(hits=int(S['hit'].sum()),aesthetic=float(S['aesthetic'].mean()),
                         alignment=float(S['alignment'].mean()),diversity=float(S['diversity'].mean()),
                         unique=len({v[0] for v in hh.values()}))
        if m=='reference':
            times=[x['seconds']*1000 for x in logs]
            row.update(gpu=max(x['peak_gpu'] for x in logs),rss=max(x['rss_kb']*1024 for x in logs))
            records=logs
        else:
            records=[read_row for k,read_row in sorted(read(g+'_'+m).items())]
            times=[v['ms'] for v in records]
            row.update(gpu=0,rss=max(v['rss'] for v in records),links=sum(bool(v['links']) for v in records),
                       changed=sum(hh[k]!=hashes['named'][k] for k in keys))
            if g!='fresh':
                row['correct_link']=sum(any(t['kind'][6:] in p.get('targets',[p.get('target')]) for t in v['links'])
                                        for p,v in zip(ps,records[::2]))
        assert len(records)==len(keys)
        for k,v in zip(keys,records):
            assert hh[k][0]==v['sha'] and v['seed']==ps[int(k[:2])]['seeds'][int(k[-1])]
        row['ms']=np.percentile(times,[50,95]).round(2).tolist()
        if g=='fresh':
            det=[presence[m+'/'+k] for k in indices]
            for k,v in zip(indices,det):assert set(v)==set(targets[k[:2]]['wanted'].values())
            S['all_classes']=np.array([min(v.values())>=.5 for v in det],float)
            row.update(parti=int(S['hit'][:96].sum()),coco=int(S['hit'][96:].sum()),
                       nearest=np.percentile([nearest[m+'/'+k]['max'] for k in keys],[50,95,100]).round(5).tolist(),
                       all_classes=[int(S['all_classes'].sum()),len(indices)],
                       multi=[sum(min(v.values())>=.5 for v in det if len(v)>1),sum(len(v)>1 for v in det)])
        if g=='focus':
            clips=[B[m+'/'+k] for k in keys]
            for field,pred in [('subject',lambda x:x['left']['rank']==1),
                               ('anchor',lambda x:x['right']['anchor']==1),
                               ('both',lambda x:x['left']['rank']==1 and x['right']['anchor']==1),
                               ('sides',lambda x:x['left']['delta']>0 and x['right']['delta']<0)]:
                S[field]=np.array(list(map(pred,clips)),float)
                row[field]=int(S[field].sum())
            row['subject_by_stratum']={a:int(sum(x for i,x in enumerate(S['subject']) if ps[i//2]['stratum']==a)) for a in ['frequent','rare']}
            for task in ('color','noun'):
                edits=[x[task] for x in clips if task in x]
                row[task+'_tests']=len(edits)
                row[task+'_right_median']=float(np.median([x['right'] for x in edits]))
                row[task+'_left_median']=float(np.median([x['left'] for x in edits]))
                local=np.array([x['left']>=.03 and x['right']<.01 for x in edits],float)
                S[task+'_local']=np.repeat(local,len(keys)//len(edits))
                row[task+'_local']=int(sum(local))
                if task=='color':
                    S['color_sign']=np.repeat([float(x['red_blue']>8) for x in edits],2)
                    row['color_sign']=int(S['color_sign'].sum()/2)
                    row['grounded_edit']=sum(v['red_blue']>8 and v['right']<.01 and
                        all(z['left']['rank']==1 and z['right']['anchor']==1 for z in [clips[4*(i//2)+i%2],clips[4*(i//2)+i%2+2]])
                        for i,v in enumerate(edits))
    for a,b in [('contrast','blind'),('matched','blind'),('contrast','matched'),('whole','named'),
                ('transfer','contrast'),('whole','single'),('single','named'),('whole','reference'),
                ('contrast','named'),('blind','named'),('named','reference')]:
        paired=out['paired'][a+'_minus_'+b]={}
        for field,x in data[a].items():
            ix=np.arange(len(keys))//(8 if g=='focus' else 2)
            if field=='all_classes':ix=np.array([int(k[:2]) for k in indices])
            paired[field]=interval(x-data[b][field],ix,g=='fresh' and field!='all_classes')
    print(g,[(m,v['hits'],v.get('both'),v.get('correct_link')) for m,v in out['methods'].items()])
    return out
if __name__=='__main__':
    data={g:evaluate(g) for g in ['fresh','natural','focus']}
    Path('results.json').write_text(json.dumps(data,indent=2)+'\n')
    print('VERIFIED')
