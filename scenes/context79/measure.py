"""Audit coverage, interventions, realized guesses and recognition at each stage."""
from plan import read,save
from context import METHODS
import numpy as np
def study(g):
    ps=read('holdout' if g=='fresh' else g)
    data={m:read(g+'_'+m) for m in METHODS}
    out={}
    ranks={(s['method'],s['key']):s['rank'] for s in read(g+'_scores')}
    def kinds(row):return [l['kind'] for l in row['layers']]
    def poses(row):return [l['figure']['images'] for l in row['layers'] if 'figure' in l]
    for m in METHODS:
        base=data['joint']
        v=out[m]={}
        rows=data[m]
        v['empty']=sum(not r['layers'] for r in rows.values())
        v['actors']=sum(bool(poses(r)) for r in rows.values())
        v['inferred']=sum(bool((r.get('proposal') or {}).get('added')) for r in rows.values())
        v['binding']=sum(bool((r.get('proposal') or {}).get('bindings')) for r in rows.values())
        v['ik']=sum(any('ik' in l.get('figure',{}) for l in r['layers']) for r in rows.values())
        v['field_change']=sum(r['field'].get('digest')!=base[k]['field'].get('digest') for k,r in rows.items())
        v['pose_change']=sum(poses(r)!=poses(base[k]) for k,r in rows.items())
        v['class_change']=sum(kinds(r)!=kinds(base[k]) for k,r in rows.items())
        v['added']=sum(len((r.get('proposal') or {}).get('added',[])) for r in rows.values())
        v['realized']=sum(c in kinds(r) for r in rows.values() for c in (r.get('proposal') or {}).get('added',[]))
        v['both_planned']=sum(set(ps[int(k[:2])]['pair'])<=set(kinds(r)) for k,r in rows.items()) if g=='natural' else None
        for label,ks in [('all',list(rows)),('expanded',[k for k in rows if data['context'][k]['proposal']['added']]),
                         ('changed',[k for k in rows if rows[k]['sha']!=base[k]['sha']])]:
            win=sum(ranks[m,k]==1 and ranks['joint',k]!=1 for k in ks)
            loss=sum(ranks[m,k]!=1 and ranks['joint',k]==1 for k in ks)
            v[label]=dict(n=len(ks),wins=win,losses=loss)
    return out
if __name__=='__main__':save('measure',{g:study(g) for g in ['fresh','natural']})
