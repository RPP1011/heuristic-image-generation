"""How much of what people describe can the system build today? Counts come from your COCO caption memory. No images, no models.
A noun counts only if `a <noun>` really becomes a scene. A pair counts only if both of its nouns do."""
import json,os,sys
from collections import Counter,defaultdict
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where; R=where.REPO
from world import scene,Unclear
# Extractor slips and words that are not things: never build these, never count them.
JUNK=set("air high working day action run walk ride fly stunt trick rest drive male wild open dark row line piece slice pile set lie edge side item corner head foot hand arm shade reflection game meal display surface shape piece base balance view area top middle kind way bunch group pair couple color case gear position stand city town orang".split())
M=json.load(open(R+'/docs/prompt-memory.json')); T=[(s,o,n) for s,Q in M['relations'].items() for _,o,n,*_ in Q if s not in JUNK and o not in JUNK]
W=Counter()
for s,o,n in T: W[s]+=n; W[o]+=n
total=sum(n for *_,n in T); adj=defaultdict(list)
for s,o,n in T:
    adj[s].append((o,n))
    if s!=o: adj[o].append((s,n))
def works(w):
    for a in ('a ','an '):
        try: scene(a+w); return True
        except (Unclear,KeyError,IndexError): pass
    return False
def pairs(K): return sum(n for s,o,n in T if s in K and o in K)/total
if __name__=='__main__':
    K={w for w in W if works(w)}; print(f"{len(W)} nouns in use, {total} described pairs. Working today: {len(K)} nouns, {100*pairs(K):.1f}% of pairs, {100*sum(W[w] for w in K)/sum(W.values()):.1f}% of mentions"); print(' ',', '.join(sorted(K)))
    todo=set(W)-K; order=[]
    while todo and len(order)<600:
        b=max(todo,key=lambda w:sum(n for o,n in adj[w] if o in K or o==w)+1e-3*W[w]); todo.remove(b); K.add(b); order.append((b,pairs(K)))
    for n in (10,25,50,100,150,200,300,400,500):
        if n<=len(order): print(f"next {n:3}: {100*order[n-1][1]:.1f}% of pairs")
    json.dump([dict(rank=i+1,noun=b,pairs_after=round(p,4),mentions=W[b]) for i,(b,p) in enumerate(order)],open(where.GOAL+'/backlog.json','w'),indent=0)
    for a,b in ((0,50),(50,100),(100,200)): print(f"\n{a+1}-{b}:",', '.join(w for w,_ in order[a:b]))
