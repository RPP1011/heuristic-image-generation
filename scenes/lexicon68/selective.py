"""Exploratory sentence-level abstention. No evaluation data or weights at inference."""
from lexicon import Lexicon,dictionary
from vista import Vista
from scope import Scope

def accept(b):
    if b['source'] in ('modifier','both'):return True
    a=b['ancestry'];c=b['caption']
    if b['source']=='ancestry':
        if c and c['kind']!=b['kind']:return False
        return a['depth']==0 or (a['senses']==1 and a['depth']<=4)
    # Favor terms that replace an explicit name across different captions.
    # A lower Wilson bound discounts tiny counts.
    n=c['images'];p=c['hits']/n;z=1.645
    lo=(p+z*z/(2*n)-z*(p*(1-p)/n+z*z/(4*n*n))**.5)/(1+z*z/n)
    if a and a['kind']!=b['kind']:return False
    return lo>=.69 and c['same']<.15*c['hits'] and c['head']>=.55 and c['margin']>=.15

class Selective(Lexicon):
    def __init__(self):super().__init__('lexicon')
    def rewrite(self,text):
        expanded,b=dictionary().parse(text,'lexicon')
        return Scope.rewrite(self,expanded if all(map(accept,b)) else text)
    def plan(self,text,seed):
        p=Vista.plan(self,text,seed)
        _,b=dictionary().parse(text,'lexicon')
        ok=all(map(accept,b))
        p.update(method68='selective',bindings=b if ok else [],rejected=[] if ok else b)
        return p
