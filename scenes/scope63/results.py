"""Offline, paired comparisons from committed per-image records."""
from report import read,interval
from pathlib import Path
import json,numpy as np
CPU=['guided','scoped','bound','link']

def trial(g):
    paired=g=='contrast'
    prompts=read('holdout' if g=='fresh' else g)
    keys=[f'{i:02d}-{j}' for i in range(len(prompts)) for j in (0,1)]
    methods=CPU+(['space','reference'] if paired else [])
    hashes=read(g+'_hashes')
    vals=read(g+'_scores')+(read('space_scores') if paired else [])
    vs={(v['method'],v['key']):v for v in vals}
    assert len(vs)==len(vals)==len(methods)*len(keys)
    edits=read('edits')
    if paired:contact=read('contact')
    if g=='focus':binding=read('binding')
    if g=='fresh':dets=read('fresh_presence')
    measures={};out={}
    for m in methods:
        ref=m=='reference'
        if ref:
            lines=Path('contrast.jsonl').read_text().splitlines()
            data={k:json.loads(t) for k,t in zip(keys,lines)}
        else:data=read(g+'_'+m)
        assert len(data)==len(keys)
        for k in keys:
            assert data[k]['seed']==prompts[int(k[:2])]['seeds'][int(k[-1])]
            if m!='space':assert hashes[m][k][0]==data[k]['sha']
        r=[vs[m,k] for k in keys]
        v=measures[m]=dict(hit=np.array([int(t['rank']==1) for t in r]),
              align=np.array([t['align'] for t in r]),aesthetic=np.array([t['aesthetic'] for t in r]),
              diversity=np.repeat([t['seed_distance'] for t in r[::2]],2))
        times=[d['seconds']*1000 if ref else d['ms'] for d in data.values()]
        res=out[m]=dict(hits=int(v['hit'].sum()),align=round(float(v['align'].mean()),6),
            aesthetic=round(float(v['aesthetic'].mean()),6),diversity=round(float(v['diversity'].mean()),6),
            unique=len(set(q['sha'] for q in data.values())),ms=np.percentile(times,[50,95]).round(2).tolist(),
            rss=max(q['rss_kb']*1024 if ref else q['rss'] for q in data.values()),
            gpu=max(q.get('peak_gpu',0) for q in data.values()))
        if g!='fresh':
            tests=edits[g+'/'+('link' if m=='space' else m)]
            if m=='space':assert all(d['sha']==hashes['link'][k][0] for k,d in data.items() if int(k[:2])<16)
            exact=[];local=[];right=[];left=[]
            for k,t in sorted(tests.items()):
                exact.append(int(t['exact']))
                local.append(int(t['fraction']<.01 and t['color']>8))
                if not ref:
                    other=f'{int(k[:2])+1:02d}'+k[2:]
                    for side,changes in enumerate([left,right]):
                        changes.append(int(data[k]['layers'][side]['donors']!=data[other]['layers'][side]['donors']))
            res.update(exact=sum(exact),local=sum(local),edits=len(tests))
            if not ref:res.update(right_changes=sum(right),left_changes=sum(left))
        if paired:
            res['groups']={}
            for group in ['tint','direction','action','support']:
                a=[k for k in keys if prompts[int(k[:2])]['group']==group and int(k[:2])%2==0]
                t=[]
                for k in a:
                    b=f'{int(k[:2])+1:02d}'+k[2:]
                    delta=(vs[m,k]['action_margin']+vs[m,b]['action_margin'])/2
                    if data[k]['sha']==data[b]['sha']:delta=0.
                    t.append(int(delta>1.e-6)+.5*int(abs(delta)<=1.e-6))
                res['groups'][group]=dict(wins=sum(t),ties=t.count(.5),n=len(t))
                v['match_'+group]=np.array(t)
        if g=='focus':
            v['exact']=np.array(exact);v['local']=np.array(local)
            v['right_changes']=np.array(right)
            assert m!='link' or all(data[k]['sha']==hashes['bound'][k][0] for k in keys)
            v['both']=np.array([int(binding[m+'/'+k]['left']['rank']==1 and binding[m+'/'+k]['right']['anchor']==1) for k in keys])
            res['both']=int(v['both'].sum())
        if g=='fresh':
            res['used']=sum(bool(q['operator']) for q in data.values())
            res['detected']=sum(min(x.values())>=.5 for k,x in dets.items() if k.startswith(m+'/'))
            res['empty']=sum(not q['layers'] for q in data.values())
            res['repeated']=sum([l['donors'][1] for l in data[k]['layers']]==[l['donors'][1] for l in data[k[:-1]+'1']['layers']] for k in keys[::2] if data[k]['layers'])
    if paired:
        for m in ['bound','link','space']:
            data=read('contrast_space') if m=='space' else {k:contact[m+'/'+k] for k in keys}
            for j,side in enumerate(['interaction','beside']):
                obs=[data[k] for k in keys if int(k[:2])>=32 and int(k[:2])%2==j]
                out[m][side]=dict(n=len(obs),touching=sum(t['gap']<=4 for t in obs),
                        obscured=sum(t['hidden']>.5 for t in obs),gap=float(np.median([t['gap'] for t in obs])))
    ci={}
    pairs=[('scoped','guided'),('bound','scoped'),('bound','guided'),('link','bound'),('link','guided')]
    if paired:pairs+=[('space','link'),('space','reference'),('link','reference')]
    for a,b in pairs:
        row=ci[a+'_minus_'+b]={}
        for label,x in measures[a].items():
            # A cluster is a prompt, a four-prompt color block, or a two-prompt intervention.
            n=96 if g=='fresh' else 24 if g=='focus' else 8 if label.startswith('match_') else 32
            groups=np.repeat(np.arange(n),len(x)//n)
            row[label]=interval(x-measures[b][label],groups,g=='fresh')
    print(g,[(k,x['hits']) for k,x in out.items()])
    return dict(methods=out,paired=ci)
if __name__=='__main__':
    result={g:trial(g) for g in ('contrast','focus','fresh')}
    Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('SUMMARY')