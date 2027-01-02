"""Share of real text the parser accepts as written. COCO captions are tried whole, prompts by their first clause."""
import re,random; from collections import Counter
import prompts_cov as P, find_things as T, world as W
r=random.Random(5)
for k,v in P.D.items():
    S=r.sample(v,min(3000,len(v))); ok=known=0; why=Counter()
    for x in S:
        c=x.strip(" .\n") if k=="COCO val2017" else T.first(x); n=set(T.nouns(c)); kn=bool(n) and all(P.ok(w) for w in n); known+=kn
        try: W.scene(c); ok+=1
        except W.Unclear as e: why[re.sub(r"'.*?'","X",str(e))[:60]]+=kn
    print(f"{k}: {ok/len(S):.1%} build, {known/len(S):.1%} have every noun known. Refused although the nouns are known:",why.most_common(8))
