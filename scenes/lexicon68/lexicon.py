"""Compile unsupported phrases to drawing categories, keeping evidence on the program."""
import re
from functools import lru_cache
from vista import Vista
from plan import read
from motif import ALIASES,COLORS,NUM
from graft import supplied,normalize
from fit import stem,head,BOUND,STOP
METHODS=['vista','ancestry','caption','lexicon']
BLOCK=STOP|set(COLORS)|set(NUM)|set('all each everyone not no none cannot can could has should close way part half middle left right around full looking making inside outside same kind standing open line front back background foreground single near pair double just time place looking high room long short closeup above below down far behind surrounded'.split())
CUES=set('a an the one two three four many some few his her their another these those several every this that'.split())
def phrases(text):
    return list(re.finditer('[a-z]+',text.lower()))

class Dictionary:
    def __init__(self):
        self.tree=read('tree')
        self.caption=read('terms')
        self.known={k:'region'+v for k,v in supplied().items()}
        for name in read('selected'):
            for w in [name]+ALIASES.get(name,'').split():self.known[normalize(w)]=name

    def parse(self,text,mode):
        matches=phrases(text)
        seq=[s.group() for s in matches]
        covered={};familiar=set()
        def spans(i,limit):
            for j in range(min(i+limit,len(seq)),i,-1):
                a=matches[i].start();b=matches[j-1].end()
                if re.fullmatch('[a-zA-Z -]+',text[a:b]):yield j,a,b,' '.join(seq[i:j])
        # Don't steal recognized nouns or pieces of compound names.
        for i in range(len(seq)):
            if i in covered:continue
            for j,a,b,s in spans(i,4):
                name=self.known.get(normalize(s))
                if name is not None:
                    covered.update({z:name for z in range(i,j)})
                    familiar.add(name)
                    break
        picks=[];used=set(familiar)
        for i,w in enumerate(seq):
            if i in covered:continue
            for j,a,b,s in spans(i,3):
                if any(t in covered for t in range(i,j)):continue
                if w in BLOCK or seq[j-1] in BLOCK:continue
                if seq[j-1].endswith(('ing','ly','ed')) or len(s)<3:continue
                if not head(seq,j-1) and not re.match(r'\s*[,.;!?]',text[b:]):continue
                if set(seq[max(0,i-3):i])&{'without','no','not','never','neither'}:continue
                base=' '.join(map(stem,seq[i:j]))
                cap=self.caption.get(base)
                anc=self.tree.get(s,self.tree.get(base))
                cue=i==0 or bool(set(seq[max(0,i-3):i])&CUES) or w.endswith('s')
                strong=cap and cap['score']>=.39 and cap['margin']>=.115 and cap['head']>=.32 and cap['other']>=4
                is_noun=anc and anc['depth']<=5 and (cue or anc['senses']==1) and (anc['kind']!='person' or cue)
                if mode=='caption':source='caption' if strong else None
                elif mode=='ancestry':source='ancestry' if is_noun else None
                else:
                    source=None
                    if strong and (cue or cap['score']>=.6):source='caption'
                    if is_noun and (not source or anc['depth']<2):source='ancestry'
                    if is_noun and cap and cap['kind']==anc['kind']:source='both'
                if not source:continue
                name=(cap if source=='caption' else anc)['kind']
                if name in used:continue
                plural=seq[j-1]!=stem(seq[j-1]) and not name.endswith('s')
                target=name+('s' if plural else '')
                picks.append(dict(span=[a,b],phrase=text[a:b],target=target,kind=name,source=source,
                                  caption=cap,ancestry=anc))
                covered.update({z:name for z in range(i,j)})
                used.add(name)
                break
        if mode=='lexicon':
            # A color separated from a noun by a short modifier is still a color.
            for i,w in enumerate(seq):
                if w!='orange' or i+1>=len(seq) or i+1 in covered:continue
                for j in range(i+1,min(i+4,len(seq))):
                    if seq[j] in BOUND or ',' in text[matches[i].end():matches[j].start()]:break
                    if j in covered:
                        picks.append(dict(span=list(matches[i].span()),phrase=w,target='hueorange',kind=None,source='modifier'))
                        break
        picks.sort(key=lambda q:q['span'])
        query=text
        for q in reversed(picks):
            a,b=q['span'];query=query[:a]+q['target']+query[b:]
        return query,picks
@lru_cache(1)
def dictionary():return Dictionary()

class Lexicon(Vista):
    def __init__(self,method='lexicon'):
        if method not in METHODS:raise ValueError(method)
        super().__init__()
        self.mode68=method
        if method!='vista':dictionary()

    def rewrite(self,text):
        if self.mode68!='vista':text=dictionary().parse(text,self.mode68)[0]
        return super().rewrite(text)
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method68']=self.mode68
        p['bindings']=dictionary().parse(text,self.mode68)[1] if self.mode68!='vista' else []
        return p
