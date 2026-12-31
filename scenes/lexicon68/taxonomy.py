"""Compile a compact noun ancestry index from WordNet 3.0 and LVIS v1."""
from pathlib import Path
from collections import defaultdict
import ast,zipfile,json,hashlib,re
from fit import read,save
def checked(f,digest):
    b=Path(f).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    return b
def build():
    raw=checked('lvis.py','2fd8d25a76e465710bb87af0f9d7591ff3292e2eeb14bf921a6277c4fe67fc6a')
    labels=ast.literal_eval(next(n.value for n in ast.parse(raw).body if isinstance(n,ast.Assign)))
    checked('wordnet.zip','cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59')
    senses={};parents=defaultdict(set);lemmas={}
    with zipfile.ZipFile('wordnet.zip') as z:
        Path('WORDNET-LICENSE.txt').write_bytes(z.read('wordnet/LICENSE'))
        for line in z.read('wordnet/index.noun').decode().splitlines():
            if line.startswith(' '):continue
            f=line.split();senses[f[0]]=f[-int(f[2]):]
        for line in z.read('wordnet/data.noun').decode().splitlines():
            if line.startswith(' '):continue
            f=line.split('|')[0].split();j=4+2*int(f[3],16)
            lemmas[f[0]]=f[4].lower()
            for i in range(j+1,j+1+4*int(f[j]),4):
                if f[i]=='@':parents[f[0]].add(f[i+1])
    supported=read('names')
    roots=defaultdict(set)
    for r in labels:
        if str(r['id']) not in supported:continue
        token,_,index=r['synset'].rsplit('.',2)
        choices=senses.get(token.lower(),[])
        if len(choices)>=int(index):roots[choices[int(index)-1]].add('region'+str(r['id']))
    # Use the first noun sense for a canonical COCO name unless an explicit sense is required.
    fixes={'person':'person.n.01','car':'car.n.01','dog':'dog.n.01','cat':'cat.n.01',
           'bear':'bear.n.01','cow':'cow.n.01','mouse':'mouse.n.04','train':'train.n.01',
           'orange':'orange.n.01','sports ball':'ball.n.01','tv':'television_receiver.n.01',
           'remote':'remote_control.n.01','cell phone':'cellular_telephone.n.01',
           'tie':'necktie.n.01','keyboard':'computer_keyboard.n.01','cup':'cup.n.01',
           'motorcycle':'motorcycle.n.01','skis':'ski.n.01','baseball glove':'baseball_glove.n.01'}
    for name in read('selected'):
        token,_,index=fixes.get(name,name.replace(' ','_')+'.n.01').rsplit('.',2)
        choices=senses.get(token,[])
        if len(choices)>=int(index):roots[choices[int(index)-1]]={name}
    result={}
    for token,ids in sorted(senses.items()):
        if not re.fullmatch('[a-z]+(?:_[a-z]+){0,2}',token) or len(token)<3:continue
        level={ids[0]:[lemmas[ids[0]]]}
        for d in range(7):
            paths={c:path for v,path in level.items() for c in roots.get(v,())}
            if paths:
                if len(paths)==1:
                    c,path=next(iter(paths.items()))
                    result[token.replace('_',' ')]=dict(kind=c,depth=d,senses=len(ids),path=path)
                break
            level={u:path+[lemmas[u]] for v,path in sorted(level.items()) for u in sorted(parents[v])}
            if not level:break
    save('tree',result)
    print('TREE',len(roots),len(result))
if __name__=='__main__':build()
