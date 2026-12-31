"""Per-layer and per-label summaries. Resample whole prompts, retaining repeated layers."""
from report import read,interval
from pathlib import Path
import numpy as np,json
def main():
    obj=read('nouns');rows=obj['rows']
    plans=read('confirm/programs')
    plates=read('confirm/plates')
    expected=[(k,i,p['kind'],plates[k][i]['annotation']) for k,v in plans.items() for i,p in enumerate(v['layers'])]
    assert expected==[(r['key'],r['layer'],r['label'],r['annotation']) for r in rows]
    groups=np.array([int(r['key'][:2]) for r in rows])
    labels=sorted(set(r['label'] for r in rows))
    out=dict(n=len(rows),prompts=len(set(groups)),labels=len(labels),methods={},paired={})
    Z={}
    for m in ['motif','ink','press','rigid','photo']:
        ranks=np.array([r[m]['rank'] for r in rows])
        Z[m]=(ranks==1).astype(float)
        by={t:[sum(r['label']==t and r[m]['rank']==1 for r in rows),sum(r['label']==t for r in rows)] for t in labels}
        out['methods'][m]=dict(first=int(sum(ranks==1)),topfive=int(sum(ranks<=5)),median=float(np.median(ranks)),
            macro=float(np.mean([a/b for a,b in by.values()])),by=by)
    for m in ['motif','ink','rigid','photo']:
        out['paired']['press_minus_'+m]=interval(Z['press']-Z[m],groups,True)
    Path('panels.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['paired'])
    print('VERIFIED')
if __name__=='__main__':main()
