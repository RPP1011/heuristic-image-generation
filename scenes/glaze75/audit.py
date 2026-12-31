"""Check changed outputs, cue coverage, and how much of the template survives."""
from plan import read,save,sha
from glaze import *
from manifest import METHODS as ALL
import sys
def measure():
    def vec(x):
        m=cv.resize(x.astype('f'),(28,28),interpolation=cv.INTER_AREA)
        z=m.ravel()-m.mean()
        return z/max(.0001,np.linalg.norm(z))
    def crop(m):
        y,x=np.where(m>.15)
        return m[y.min():y.max()+1,x.min():x.max()+1]
    names=list(index())
    x=np.stack([vec(crop(swatch(k)[:,:,3]/255)) for k in names])
    bank=np.stack([x,x.reshape(-1,28,28)[:,:,::-1].reshape(len(x),-1)])
    out={}
    for g in ('fresh','natural'):
        for k,r in read(g+'_glaze').items():
            for i,l in enumerate(r['layers']):
                if 'material' not in l:continue
                _,m,_,_=surface(l)
                assert sha(m.tobytes())==l['alpha']
                sims=(bank@vec(crop(m))).max(0)
                true=names.index(l['material'])
                out[f'{g}/{k}/{i}']=dict(name=l['material'],closest=names[int(sims.argmax())],
                   similarity=round(float(sims[true]),6),rank=1+int((sims>sims[true]).sum()))
    save('matches',out)
def report():
    matches=list(read('matches').values())
    out=dict(total=len(matches),top1=sum(r['name']==r['closest'] for r in matches),
        median=float(np.median([r['similarity'] for r in matches])),vocabulary=len(vocab()),
        subjects=len(index()),distinct=len({r['name'] for r in matches}))
    for g in ('natural','fresh'):
        a=read(g+'_joint');b=read(g+'_glaze');c=read(g+'_extend')
        scores={(r['method'],r['key']):r for r in read(g+'_scores')}
        rows=out[g]={}
        def row(name,keys):
            rows[name]=dict(n=len(keys),hits={m:sum(scores[m,k]['rank']==1 for k in keys) for m in ALL})
        row('empty',[k for k in a if not a[k]['layers']])
        row('new',[k for k in a if not any(l['word'] for l in a[k]['layers']) and b[k]['active']])
        row('extended',[k for k in a if c[k]['active']])
        row('rerouted',[k for k in a if b[k]['active']])
        row('nochange',[k for k in a if not b[k]['active']])
        row('two_materials',[k for k in a if sum('material' in l for l in b[k]['layers'])==2])
        if g=='natural':
            vals={}
            for k in sorted(a):
                i=int(k[:2])
                if i%2:continue
                other=f'{i+1:02d}'+k[2:]
                tags=[sum(l.get('tone') is not None and 'material' in l for l in b[t]['layers']) for t in (k,other)]
                key=str(min(tags));rec=vals.setdefault(key,dict(n=0,both={m:0 for m in ALL}))
                rec['n']+=1
                for m in ALL:rec['both'][m]+=int(all(scores[m,t]['swap_margin']>0 for t in (k,other)))
            rows['binding']=vals
    save('audit',out)
if __name__=='__main__':
    if '--report' not in sys.argv:measure()
    report()
