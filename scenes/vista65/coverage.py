"""Post-hoc diagnosis. Bucket by the previous planner before any rendering."""
from report import read
from plan import save
def coverage():
    scores={(s['method'],s['key']):s for s in read('fresh_scores')}
    baseline=read('fresh_gesture')
    out={}
    for k,v in sorted(baseline.items()):
        layers=v['layers']
        n=len(set(l['word'] for l in layers if l['word']))
        cat='empty' if not layers else 'inferred' if not n else 'one' if n==1 else 'multiple'
        bucket=out.setdefault(cat,dict(keys=[],gesture=0,vista=0,reference=0,gained=[],lost=[]))
        bucket['keys'].append(k)
        hit=lambda m:int(scores[m,k]['rank']==1)
        for m in ('gesture','vista','reference'):bucket[m]+=hit(m)
        if hit('gesture')!=hit('vista'):bucket['gained' if hit('vista') else 'lost'].append(k)
    return out
if __name__=='__main__':
    for name,row in coverage().items():print(name,len(row['keys']),{k:v for k,v in row.items() if k!='keys'})
    save('coverage',coverage())
