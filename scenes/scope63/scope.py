"""Local caption evidence, independent color controls and relative geometry."""
from stream import Stream,Engine,rank,generate,COLORS,read
from motif import choose_mode,ALIASES,NUM
from plan import tokens
from links import place
import numpy as np
import re,copy

ARMS=('guided','scoped','bound','link')

def adjust(query,classes):
    # Only interpret orange as a modifier directly before a recognized head.
    nouns={n.split()[0] for n in classes}|{w for s in ALIASES.values() for w in s.split()}
    def rewrite(m):
        w=m[1].lower()
        return 'hueorange' if w in nouns or w.rstrip('s') in nouns else m[0]
    q=re.sub(r'\borange\b(?=\s+([a-z0-9]+))',rewrite,query,flags=re.I)
    # Repetition with a new explicit color starts another noun phrase.
    colors='|'.join(list(COLORS)+['hueorange'])
    return re.sub(r'\b(a|an)\s+(?=(?:'+colors+r')\s+)', 'one ',q,flags=re.I)

def scopes(plan):
    query=plan['query'].lower()
    cursor=0
    last=None
    loc=[]
    for q in plan['layers']:
        word=q['word']
        if not word:
            loc.append(None);continue
        m=re.search(r'\b'+re.escape(word)+r'\b',query[cursor:])
        if not m:
            loc.append(last if last and last[2]==word else None);continue
        # If a noun appears multiple times and also has a count, assign the
        # extra slots to the first occurrence before consuming the next.
        if last and last[2]==word and last[3]>0:
            last[3]-=1;loc.append(last);continue
        start=cursor+m.start();end=cursor+m.end()
        prefix=re.findall('[a-z0-9]+',query[cursor:start])[-4:]
        count=next((int(t) if t.isdigit() else NUM[t] for t in reversed(prefix)
                    if t in NUM or (t.isdigit() and len(t)==1)),1)
        last=[start,end,word,count-1]
        loc.append(last);cursor=end
    names={r['kind']:r['phrase'] for r in plan['links']}
    refs=[]
    for q,pos in zip(plan['layers'],loc):
        if pos is None:
            refs.append((q['kind'],None));continue
        a,b,w,_=pos
        prev=max([s[1] for s in loc if s and s[1]<=a] or [0])
        nxt=min([s[0] for s in loc if s and s[0]>=b] or [len(query)])
        chunks=re.split(r'\b(?:a|an|the|one|of|by|in|at|on|and|over|under|to|with|beside|inside|behind|near|holding|riding)\b|[,.;]',query[prev:a])
        prefix=re.findall('[a-z0-9]+',chunks[-1])[-3:]
        head=names.get(q['kind'],w)
        after=re.match(r'\s+(?:is\s+)?([a-z]+ing)\b',query[b:nxt])
        words=prefix+[head]+([after[1]] if after else [])
        refs.append((' '.join(words).replace('hueorange','orange'),(a,b)))
    return refs

def local_views(lib,plan,terms):
    # Match the previous planner's per-slot Gumbel noise exactly.
    rng=np.random.default_rng(plan['seed'])
    for q,words in zip(plan['layers'],terms):
        modes=lib.planner['classes'][q['kind']]
        old=copy.deepcopy(rng)
        assert choose_mode(modes,tokens(plan['query']),old)==q['view']
        q['view']=choose_mode(modes,tokens(words),rng)
        rng.standard_normal(9);rng.integers(0,2);rng.normal()

class Scope(Stream):
    def __init__(self,method='link'):
        if method not in ARMS:raise ValueError(method)
        super().__init__('guided')
        self.mode=method
        if method=='link':self.stats=read('geometry')
    def rewrite(self,text):
        query,trace=super().rewrite(text)
        if self.mode in ('bound','link'):
            query=adjust(query,self.lib.planner['classes'])
        return query,trace
    def plan(self,text,seed):
        if self.mode=='guided':return super().plan(text,seed)
        p=Engine.plan(self,text,seed)
        refs=scopes(p)
        bound=self.mode in ('bound','link')
        terms=[]
        for q,(phrase,span) in zip(p['layers'],refs):
            if bound:
                if span and 'hueorange' in p['query'][:span[0]].lower().split()[-3:]:
                    q['tone']='orange'
                phrase=' '.join(t for t in phrase.split() if t.lower() not in COLORS or t.lower()==q['word'])
            terms.append(phrase)
        if bound:local_views(self.lib,p,terms)
        for q,term,(_,span) in zip(p['layers'],terms,refs):
            q['scope']=term
            q['span']=span
            rank(self.lib,self.catalog,q,term)
            for key in ('shape','surface','weights','slot','warp'):q.pop(key,None)
            q.update(strength=.65,ink=1.)
        p['policy']=self.mode
        if self.mode=='link' and len(refs)==2:
            x,y=[s for _,s in refs]
            if x and y and x[1]<=y[0]:
                place(p,p['query'][x[1]:y[0]].lower().strip(),self.stats)
        return p
    def render(self,p):return execute(self.lib,p)

def execute(lib,p):
    order=p.get('operator',{}).get('order')
    if order:
        p=dict(p,layers=[p['layers'][j] for j in order])
    return generate(lib,p)