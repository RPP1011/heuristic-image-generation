"""Exploratory placement ablation. Reuse Folio's surfaces, scene, illumination and prompts."""
import copy,sys,json
from pathlib import Path
import numpy as np
from plan import read,save,sha
variants=['still','together']

def intervention(p):
    return len(p['layers'])>1 and p['backdrop'].get('fit') and not p['backdrop']['fit']['rigid'] and any('figure' in l for l in p['layers'])

def render(g):
    from folio import engine,arrange,illuminate
    from stream import encode
    e=engine('region')
    rows=read(g+'_folio')
    ps=read('holdout' if g=='fresh' else g)
    h={m:{} for m in variants}
    dest=Path('group85',g)
    for m in h:(dest/m).mkdir(parents=True,exist_ok=True)
    changed=[]
    for k,r in rows.items():
        source=Path(g,'folio',k+'.png')
        assert sha(source.read_bytes())==r['sha']
        use=intervention(r)
        if use:
            changed.append(k)
            p=e.plan(ps[int(k[:2])]['text'],r['seed'])
            control=copy.deepcopy(p)
            arrange(control);illuminate(control)
            assert sha(encode(e.render(control)))==r['sha']
        for m in variants:
            path=dest/m/(k+'.png')
            if not use:
                if path.exists() or path.is_symlink():path.unlink()
                path.symlink_to(source.resolve())
                h[m][k]=[r['sha'],0]
                continue
            q=copy.deepcopy(p)
            if m=='together':
                # Enter the preexisting rigid group branch without editing the original relation.
                arrange(dict(q,changes81=dict(q['changes81'],edge=True)))
                assert q['backdrop']['fit']['rigid']
            illuminate(q)
            assert [l['donors'] for l in q['layers']]==[l['donors'] for l in r['layers']]
            b=encode(e.render(q))
            if path.is_symlink():path.unlink()
            path.write_bytes(b)
            h[m][k]=[sha(b),0]
    save('group85/'+g+'_hashes',h)
    save('group85/'+g+'_changed',changed)
    print(g,len(changed),flush=True)

def report():
    from pair import feature,box,score
    from report import interval
    out={}
    for g in ['natural','fresh']:
        ps=read(g if g=='natural' else 'holdout')
        keys=sorted(read(g+'_folio'))
        changed=read('group85_'+g+'_changed')
        scores={(r['method'],r['key']):r for r in read(g+'_scores')+read('group85_'+g+'_scores')}
        if g=='natural':
            boxes=read(g+'_boxes');boxes.update(read('group85_'+g+'_boxes'))
        result=out[g]=dict(n=len(keys),affected=len(changed))
        vectors={}
        for m in ['folio']+variants:
            values={'hit':[],'aesthetic':[],'alignment':[]}
            if g=='natural':values.update(both=[],close=[])
            for k in keys:
                s=scores[m,k]
                values['hit'].append(int(s['rank']==1))
                values['aesthetic'].append(s['aesthetic']);values['alignment'].append(s['align'])
                if g=='natural':
                    q=ps[int(k[:2])]
                    det=[boxes[m+'/'+k][name] for name in q['pair']]
                    both=all(t[0]>=.5 for t in det)
                    ref=feature(*map(box,q['boxes']))
                    close=both and score(feature(*(box(t[1],True) for t in det)),ref)['close']
                    values['both'].append(int(both));values['close'].append(int(close))
            vectors[m]={t:np.array(z) for t,z in values.items()}
            result[m]={t:round(float(np.mean(z)),6) if t in ('aesthetic','alignment') else int(sum(z)) for t,z in values.items()}
        for m in variants:
            result[m+'_minus_folio']={t:interval(v-vectors['folio'][t],np.array([int(k[:2]) for k in keys]),g=='fresh')
                for t,v in vectors[m].items()}
        print(g,result['together'],result['still'])
    save('group85',out)

if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:render(sys.argv[1])
