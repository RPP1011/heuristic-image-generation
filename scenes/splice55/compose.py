"""Translate noun descendants, then choose a traceable relative layout."""
from splice import *
from plan import root
from motif import ALIASES,NUM

@lru_cache(1)
def lex():return read('lexicon')
@lru_cache(1)
def layouts():return read('position')

def expand(db,text):
    # Preserve explicit parser matches and longer multiword category names.
    allowed=lex()
    reserved=set(db['classes'])|{word for words in ALIASES.values() for word in words.split()}
    reserved.update(NUM);reserved.update(COLORS)
    occupied=set()
    for term in reserved:
        for m in re.finditer(r'\b'+re.escape(term)+r'(?:s|es)?\b',text.lower()):
            occupied.update(range(*m.span()))
    tokens=list(re.finditer('[a-z]+',text.lower()))
    out=[];trace=[];end=0
    for i,t in enumerate(tokens):
        if t.start()<end or t.start() in occupied:continue
        for n in (3,2,1):
            if i+n>len(tokens):continue
            j=tokens[i+n-1].end()
            if any(k in occupied for k in range(t.start(),j)):continue
            words=text[t.start():j].lower()
            phrase=words if words in allowed else root(words)
            name=allowed.get(phrase)
            if not name:continue
            # Many agent nouns also describe actions. Require nominal cues for these.
            if name=='person' and i and n==1 and tokens[i-1].group() not in (
              'a','an','the','young','older','old','two','one','three','some','with','of','by','and','his','her','their'):
                continue
            if len(words)<4 and n==1 and name=='person':continue
            out.extend([text[end:t.start()],name+('s' if words!=phrase and words.endswith('s') else '')])
            trace.append(dict(span=[t.start(),j],term=words,target=name))
            end=j;break
    return ''.join(out)+text[end:],trace
def reposition(plan):
    layers=plan['layers']
    if len(layers)!=2 or plan['relation'] in ['above','below']:return
    a,b=layers
    pair=a['kind']+'|'+b['kind']
    row=layouts().get(pair)
    if not row:return
    # Shrink toward the neutral template when observations are sparse.
    support=row['n']/(row['n']+24.)
    rng=np.random.default_rng(plan['seed']+14157)
    lo,mid,hi=np.array(row['q'])
    dx,dy,logsize=mid+(hi-lo)*rng.uniform(-.24,.24,3)
    strength=support*.8
    size_ratio=np.clip(np.exp(logsize*strength),.32,3.125)
    xdist=.46*(1-strength)+np.clip(dx*1.16,.17,.48)*strength
    ydist=np.clip(dy*strength*1.3,-.32,.32)
    if re.search(r'\b(next to|beside|left of|right of)\b',plan['text'].lower()):
        xdist=max(.43,xdist)
    d=.46+.18*abs(np.log(size_ratio))+.16*(.46-xdist)
    d=min(d,.92-xdist,.88-abs(ydist))
    first=d/max(1.,size_ratio)
    second=first*size_ratio
    sign=-1 if plan['relation']=='right' else 1
    for p,e,k in [(a,first,-1),(b,second,1)]:
        p.update(extent=round(e,6),x=round(.5+k*xdist*.5*sign,6),y=round(.54+k*ydist*.5,6))
    plan['placement']=dict(pair=pair,observations=row['n'],median=row['q'][1])
    # Smaller objects stay visible even when close to the supporting object.
    if first<second:layers.reverse()

def prepare(db,atlas,text,seed,enhance=False,layout=False):
    query,trace=expand(db,text) if enhance else (text,[])
    plan=make_program(db,query,seed)
    plan.update(text=text,query=query,translations=trace)
    scene=select(atlas,plan)
    if layout:reposition(scene)
    return scene
