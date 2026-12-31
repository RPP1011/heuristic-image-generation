"""Exploratory comparison conditional on what the parser resolves before rendering."""
from plan import read,save
def run():
    report={}
    for g in ['fresh','confirm','focus']:
        ps=read('holdout' if g=='fresh' else g)
        plans=read(g+'_infill')
        atlas=read(g+'_atlas')
        scores={(r['method'],r['key']):r['rank']==1 for r in read(g+'_scores')}
        counts=report[g]={}
        for i,q in enumerate(ps):
            a,b=[plans[f'{i:02d}-{j}']['query'] for j in (0,1)]
            assert a==b
            words=sorted({x['word'] for x in a['targets'] if x['word']})
            for scope in ['all',q['group']]:
                for category in (['known' if atlas[f'{i:02d}-0']['atlas']['known'] else 'unknown']+(['explicit','multiple' if len(words)>=2 else 'one'] if words else ['unresolved','inferred' if a['targets'] else 'empty'])):
                    rec=counts.setdefault(scope,{}).setdefault(category,dict(ids=[],n=0,lexical=0,infill=0,atlas=0,visual=0,reference=0))
                    rec['ids'].append(i);rec['n']+=2
                    for m in ['infill','lexical','atlas','visual','reference']:
                        rec[m]+=sum(scores[m,f'{i:02d}-{j}'] for j in (0,1))
        assert sum(counts['all'].get(k,{}).get('n',0) for k in ['explicit','unresolved'])==len(ps)*2
        print(g,{k:{m:n for m,n in v.items() if m!='ids'} for k,v in counts['all'].items()})
    save('coverage',report)
if __name__=='__main__':run()
