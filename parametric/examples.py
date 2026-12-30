"""Prepare test reconstructions with an outer call available for editing."""
import json
from pathlib import Path
from traces import read,data
from ops import walk,index,compile_doc


def scenes():
    model=json.loads(Path('model.json').read_text())
    fitted=json.loads(Path('fits.json').read_text())
    ops=model['ops']
    slots=index(ops)
    mapping={int(k):v for k,v in model['mapping'].items()}
    _,split=data()
    cases={}
    for i,doc in enumerate(read()):
        if split[i]!=9:continue
        nodes=compile_doc(doc,ops,mapping,slots)
        def disks(node):return [[x,y,r+1] for r,x,y in walk(*node,ops,slots)]
        for h,node in enumerate(nodes):
            code,x,y,args=node
            if code<8:continue
            j,tail,n=slots[code-8]
            if n<=1:continue
            key=j,tail
            candidates=cases.setdefault(key,[])
            if len(candidates)>=6 and i!=14660:continue
            other=[d for k,root in enumerate(nodes) if k!=h for d in disks(root)]
            obj=dict(id=i,op=j,count=n,x=x,y=y,tail=tail,other=other,actual=disks(node))
            obj['fit']=fitted[f'{i}-{h}']
            candidates.append(obj)
    print([(k,len(v)) for k,v in cases.items()])
    # Show a boot with room to extend, plus the first six
    # eligible test uses of each available top-level repeated operator.
    examples=[e for k,v in sorted(cases.items(),reverse=True) for e in v]
    examples.sort(key=lambda e:e['id']!=14660)
    Path('examples.json').write_text(json.dumps(examples,separators=(',',':'))+'\n')
if __name__=='__main__':scenes()
