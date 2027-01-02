"""Coverage reached by the best first N nouns added to the 24 the system started with."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import coverage as C, world as W
K={w for w in C.W if C.works(w)}; S=set("airplane,bear,bed,bench,bicycle,car,chair,couch,cup,knife,lamp,laptop,motorcycle,refrigerator,scissors,sheep,shelf,skateboard,stool,suitcase,table,teddy bear,toilet,truck".split(","))&K
n=0; todo=K-S; print("start",len(S),f"{100*C.pairs(S):.1f}%")
while todo:
    b=max(todo,key=lambda w:sum(x for o,x in C.adj[w] if o in S or o==w)+1e-3*C.W[w]); todo.remove(b); S.add(b); n+=1
    if n%100==0 or n==50: print(n,"added:",f"{100*C.pairs(S):.2f}%")
base=set("airplane,bear,bed,bench,bicycle,car,chair,couch,cup,knife,lamp,laptop,motorcycle,refrigerator,scissors,sheep,shelf,skateboard,stool,suitcase,table,teddy bear,toilet,truck".split(","))&K
val=lambda w,X:sum(x for o,x in C.adj[w] if o in X or o==w)
# The one-at-a-time order is not the best N: also start from everything and drop the least useful.
for N in (200,500):
    X=set(K)
    while len(X)>len(base)+N: X.remove(min(X-base,key=lambda w:val(w,X)))
    print(f"best {N} found: {100*C.pairs(X):.2f}%"); open(f"{where.GOAL}/best{N}.txt","w").write("\n".join(sorted(X-base)))
print(n,"added:",f"{100*C.pairs(S):.2f}%"); k=[w.replace(" ","_") for w in K]; own=[w for w in k if w in W.NOUN]; cat=[w for w in k if w in W.stock.CATEGORY]
print("own drawing",sum(not W.NOUN[w].get("setting") for w in own),"| places",sum(bool(W.NOUN[w].get("setting")) for w in own),"| synonyms",len(k)-len(own)-len(cat),"| category words",len(cat)); A=K-{w.replace("_"," ") for w in cat}; print(f"without category words: {100*C.pairs(A):.1f}%")
