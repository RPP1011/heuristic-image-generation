"""Compose learned phrase-region links with independent object slots and the existing pose route."""
from pivot import Atlas,model,Wardrobe,cases,generate
from pivot import program as prior
from motif import NUM,COLORS,ALIASES
from compose import prepare
from plan import read,root,save,sha
from mathops import *
from pathlib import Path
import re,json,random

ENGINES=['pivot','blind','named','shuffled','graft']
def normalize(t):
    return ' '.join(root(w) for w in re.findall('[a-z]+',t.lower()))
def reserved():
    return {normalize(v) for v in set(read('selected'))|{t for row in ALIASES.values() for t in row.split()}|set(COLORS)|set(NUM)}
def supplied():
    # Do not silently resolve homonyms with the order of the annotation file.
    candidates={}
    old=reserved()
    for c,labels in read('names').items():
        for label in labels:
            s=normalize(label)
            if not s or s in old:continue
            candidates.setdefault(s,set()).add(c)
    return {w:next(iter(c)) for w,c in candidates.items() if len(c)==1}

class Banks:
    def __init__(self,base,extra):
        self.base=base;self.extra=extra
        self.db={**base.db,**extra.db}
    def get(self,i,flip=False):
        return (self.extra if i>=100000000 else self.base).get(i,flip)

class Engine:
    def __init__(self,method):
        if method not in ENGINES:raise ValueError(method)
        self.method=method
        self.base=model();self.orig=Atlas();self.W=Wardrobe();cases()
        self.old=reserved()
        self.atlas=self.orig
        if method=='pivot':return
        self.atlas=Banks(self.orig,Atlas('regions.zip'))
        self.ext={**self.base,'classes':dict(self.base['classes']),'geometry':dict(self.base['geometry'])}
        for name in self.atlas.extra.db:
            # A common prior keeps slot size independent of the new noun.
            self.ext['classes'][name]=[dict(mass=1,terms={},coeff=[[0,0,0]]*4)]
            self.ext['geometry'][name]=[None,[.5,.5,.5,.5]]
        self.known={} if method=='blind' else supplied()
        self.learned={} if method in ('named','shuffled') else read('inferred')
        self.terms={**self.learned,**self.known}
        self.ids=sorted(self.atlas.extra.db)
        perm=self.ids.copy()
        random.Random(9583).shuffle(perm)
        self.wrong={name:perm[(i+1)%len(perm)] for i,name in enumerate(perm)}

    def rewrite(self,text):
        if self.method=='pivot':return text,[]
        spans=list(re.finditer('[a-z]+',text.lower()))
        out=[];trace=[];end=0
        for j,s in enumerate(spans):
            if s.start()<end:continue
            for n in (4,3,2,1):
                if j+n>len(spans):continue
                stop=spans[j+n-1].end()
                raw=text[s.start():stop]
                if re.search('[^a-zA-Z -]',raw):continue
                key=normalize(raw)
                if key in self.old:
                    out.append(text[end:stop]);end=stop;break
                c=self.terms.get(key)
                if c is None:continue
                tag='region'+c
                if self.method=='shuffled':tag=self.wrong[tag]
                trace.append(dict(span=[s.start(),stop],phrase=raw,key=key,kind=tag,
                            route='supplied' if key in self.known else 'caption'))
                suffix='s' if raw.lower().endswith('s') and not raw.lower().endswith(('ss','us','is')) else ''
                out.extend([text[end:s.start()],tag+suffix])
                end=stop;break
        return ''.join(out)+text[end:],trace

    def plan(self,text,seed):
        query,trace=self.rewrite(text)
        if not trace:
            p,img=prior(self.base,self.orig,self.W,text,seed,'pivot')
        else:
            p=prepare(self.ext,self.atlas,query,seed)
            p.update(text=text,active=False,engine='straight')
            img=None
        p.update(policy=self.method,links=trace)
        return p,img

    def render(self,p,pic=None):
        return generate(self.atlas,self.W,p,pic)
