"""Share of real prompts whose named things can all be built. Run fetch_prompts.py first."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import json,re,random,sys; from collections import Counter,defaultdict
import find_things as T, coverage as C, world as W, pyarrow.parquet as q
memo={}
T.VOCAB|={w for w in W.ISNOUN if w not in T.MEDIA|T.NAMES|T.JUNK and w not in W.COLORS and w not in ('face','leg','body')}
PART=set("face hair eye skin head hand foot body arm arms leg ear nose mouth lip tooth beard finger neck shoulder chest horn wing tail fur feather claw".split())
def ok(w):
    if w not in memo: memo[w]=C.works(w.replace('_',' ')) or w in W.COLORS      # a material word such as leather is handled as an adjective
    return memo[w]
D={}
D['DiffusionDB']=json.load(open(where.DATA+'/diffusiondb_sample.json'))
D['PartiPrompts']=[l.split('\t')[0] for l in open(where.DATA+'/parti.tsv').read().splitlines()[1:]]
D['COCO val2017']=[c for x in q.read_table(where.DATA+'/coco_val.parquet')['captions'].to_pylist() for c in x]
def stats(name,P,part=False):
    good=lambda w: ok(w) or (part and w in PART)
    F=[sorted(set(T.nouns(T.first(x)))) for x in P]; A=[sorted(set(T.nouns(x))) for x in P]
    f=[x for x in F if x]; a=[x for x in A if x]; m=Counter(w for x in a for w in x)
    print(f"{name:14} n={len(P):6} any thing: {len(a)/len(P):.0%} | mentions built {sum(n for w,n in m.items() if good(w))/sum(m.values()):.1%} | all things built: first clause {sum(all(map(good,x)) for x in f)/len(f):.1%}, whole prompt {sum(all(map(good,x)) for x in a)/len(a):.1%} | things per prompt {sum(map(len,a))/len(a):.1f} | distinct {len(m)}")
    return F,A,m
if __name__=='__main__':
    R={k:stats(k,v) for k,v in D.items()}; print('counting body parts as built:'); [stats(k,v,True) for k,v in D.items()]
    P=D['DiffusionDB']; F,A,m=R['DiffusionDB']
    print('missing top:',[(w,n) for w,n in m.most_common(900) if not ok(w)][:170])
    print('real/fictional names in first clause: %.1f%%'%(100*sum(bool(T.named(x)) for x in P)/len(P)))
    S={k:[bool(re.search(r,x)) for x in P] for k,r in T.STYLE.items()}
    for k,s in S.items(): print(f"  {k:9} {sum(s)/len(P):.1%}")
    tweak=[any(S[k][i] for k in('light','palette','medium','lens','boosters')) for i in range(len(P))]; hard=[S['geometry'][i] or S['artist'][i] for i in range(len(P))]
    print('any style',sum(a or b for a,b in zip(tweak,hard))/len(P),'decode-only',sum(a and not b for a,b in zip(tweak,hard))/len(P),'needs shape/artist',sum(hard)/len(P),'geometry words',sum(S['geometry'])/len(P),'artist',sum(S['artist'])/len(P))
