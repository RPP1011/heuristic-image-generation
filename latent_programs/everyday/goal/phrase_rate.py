"""Stricter than coverage.py: does the whole described phrase build, with its verb and preposition? No images, no models."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import collections,random
import coverage as C, world as W
rows=[(f"{'an' if s[0] in 'aeiou' else 'a'} {s} {v+' ' if v else ''}{r} {ph}",n,r,v) for s,Q in C.M['relations'].items() for r,o,n,_,v,ph in Q if s not in C.JUNK and o not in C.JUNK]
if __name__=="__main__":
    tot=sum(n for _,n,*_ in rows); ok=0; why=collections.Counter(); ex={}; good=[]; crash=[]
    for t,n,r,v in rows:
        try: W.scene(t); ok+=n; good.append((t,n))
        except W.Unclear as e: k=str(e)[:60]; why[k]+=n; ex.setdefault(k,t)
        except Exception as e: crash.append((t,repr(e)[:80])); why["CRASH "+repr(e)[:50]]+=n
    print(len(rows),"phrases; build",len(good),f"= {100*ok/tot:.1f}% of mentions; crashes",len(crash),crash[:8])
    for k,n in why.most_common(45): print(f"{100*n/tot:5.2f}%  {k}   e.g. {ex.get(k)}")
    if 'sample' in sys.argv:
        rng=random.Random(1); open(where.GOAL+"/phrases.txt","w").write("\n".join(dict.fromkeys([t for t,_ in sorted(good,key=lambda x:-x[1])[:63]]+rng.choices([t for t,_ in good],[n for _,n in good],k=63))))
