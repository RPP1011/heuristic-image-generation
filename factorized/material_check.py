"""Audit the association of tag overrides with real material groups. This is descriptive, not causal."""
from benchmark import *
def detail(x):
    gray=x.mean(1,keepdim=True)
    mask=(x.amin(1,keepdim=True)<237/255).float()
    # Shrink the mask to keep major silhouette edges out of the power estimate.
    mask=1-t.nn.functional.max_pool2d(1-mask,5,stride=1,padding=2)
    n=mask.sum((1,2,3)).clamp_min(1)
    def band(s):
        return (((gray-up(pool(gray,s),64)).square()*mask).sum((1,2,3))/n).sqrt()
    return t.stack([band(16),band(32)],1)
def audit(folder):
    rows=[]
    for c in range(6):
        model=read(folder/f'class{c}.npz')
        _,_,test,_,_,tags,counts=load(c)
        tags=tags[-len(test):]
        z,noise,source,_=draw(model,512,120033+c)
        test_values=detail(test)
        for j,label in enumerate(MATERIALS):
            if int((tags==j).sum())<10 or int(model['tag_counts'][j])<50 or j==6:continue
            zz=z.clone()
            zz[:,45:48]+=model['effect'][j]-model['effect'][source]
            pred=render(model,zz,noise)
            rows.append(dict(category=c,material=label,n=int((tags==j).sum()),observed=test_values[tags==j].mean(0).tolist(),
                             generated=detail(pred).mean(0).tolist()))
    groups=[np.array([[*r['observed'],*r['generated']] for r in rows if r['category']==c]) for c in range(6)]
    a=np.concatenate([g-g.mean(0) for g in groups if len(g)>1])
    data=dict(groups=rows,correlations=[float(np.corrcoef(a[:,i],a[:,i+2])[0,1]) for i in range(2)])
    print(len(rows),data['correlations'])
    (folder/'materials.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':audit(Path('model'))
