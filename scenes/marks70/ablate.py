"""Post hoc controls for the value of conditioning fine strokes on the parent."""
from marks import *
from plan import read,save,sha
from stream import encode
from report import interval
from pathlib import Path
import sys,json
variants=['coarse','unbound']
def generate(m):
    e=Marks('sample')
    for g in ['natural','fresh']:
        directory=Path('controls',g,m)
        directory.mkdir(parents=True,exist_ok=True)
        plans=read(g+'_sample')
        out={}
        for v in read('natural' if g=='natural' else 'holdout'):
            for j,seed in enumerate(v['seeds']):
                k=f"{v['index']:02d}-{j}"
                p=e.plan(v['text'],seed)
                for q in p['layers']:
                    if 'marks' not in q:continue
                    l,f=q['marks']['levels']
                    if m=='coarse':
                        f['gain']=0.
                    else:
                        parent=unpack(l['codes']).reshape(144,2).astype('i')
                        ids=np.where(parent[:,1]>0,parent[:,0],256)
                        nz=ids!=256
                        ids[nz]=np.random.default_rng(q['grain_seed']+7012).permutation(ids[nz])
                        rng=np.random.default_rng(q['grain_seed']+70723)
                        detail=e.transitions[ids[:,None],np.arange(4),rng.integers(128,size=(144,4))].copy()
                        gain=(parent[:,1,None]+6)/32
                        detail[:,:,1]=np.clip(np.rint(detail[:,:,1]*gain),0,255)
                        f['codes']=b64(detail.reshape(12,12,2,2,2).transpose(0,2,1,3,4).tobytes())
                b=encode(e.render(p))
                assert b[16:24]==(1024).to_bytes(4,'big')*2
                old=plans[k]
                assert seed==old['seed'] and len(p['layers'])==len(old['layers'])
                for q,a in zip(p['layers'],old['layers']):
                    assert q['donors']==a['donors']
                    # A person may have a provisional mask from the planner. Only the joint program renders.
                    if 'figure' in a:assert json.loads(json.dumps(q['figure']))==a['figure']
                    else:assert 'figure' not in q and q['alpha70']==a['alpha']
                out[k]=[sha(b),0]
                (directory/(k+'.png')).write_bytes(b)
        save('controls/'+g+'_'+m,out)
        print(g,m,len(out),flush=True)
def report(g):
    data=read(g+'_scores')+read('controls/'+g+'_scores')
    b={**read(g+'_boxes'),**read('controls/'+g+'_boxes')}
    def assemble(m):
        q=sorted((x for x in data if x['method']==m),key=lambda x:x['key'])
        keys=[x['key'] for x in q]
        assert keys==sorted(read(g+'_hashes')['sample'])
        eligible=[k for k in keys if 'sample/'+k in b]
        return dict(hit=(keys,np.array([x['rank']==1 for x in q],int)),
          alignment=(keys,np.array([x['align'] for x in q])),
          detected=(eligible,np.array([all(v[0]>=.5 for v in b[m+'/'+k].values()) for k in eligible],int)))
    val={m:assemble(m) for m in variants+['sample','wash','marks']}
    stats={m:{f:float(x.mean()) if f=='alignment' else int(x.sum()) for f,(keys,x) in v.items()} for m,v in val.items()}
    diff={}
    for a,c in [('sample','coarse'),('sample','unbound'),('marks','coarse'),('coarse','wash')]:
        row=diff[a+'_minus_'+c]={}
        for f,(keys,x) in val[a].items():
            assert val[c][f][0]==keys
            row[f]=interval(x-val[c][f][1],np.array([int(k[:2]) for k in keys]),g=='natural' or f!='detected',24 if g=='natural' else 48)
    return dict(stats=stats,paired=diff)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='report':save('controls_summary',{g:report(g) for g in ('natural','fresh')})
    elif mode=='merge':
        for g in ['fresh','natural']:save('controls/'+g+'_hashes',{m:read('controls/'+g+'_'+m) for m in variants})
    elif mode in variants:generate(mode)
    else:raise ValueError(mode)
