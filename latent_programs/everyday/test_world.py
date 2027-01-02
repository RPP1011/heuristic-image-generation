"""Consistency checks on the whole vocabulary. Geometry only: no images are judged, no models."""
import sys,random; from collections import Counter; import numpy as np; import world as W; from world import *
sys.path.insert(0,W.where.GOAL); import phrase_rate as P
T=[n for n in NOUN if not NOUN[n].get("setting")]; say=lambda n:n.replace("_"," "); SIZE={"width":0,"height":1,"depth":2}
def build(t):
    try: return scene(t)
    except Unclear: return None
# 1. every noun builds as itself, standing on the ground
r=Counter(); bad=[]
for n in T:
    s=build("a "+say(n)); ok=bool(s) and s[0]["kind"]==n and abs(bounds(s[0])[0][1])<1e-6; r[ok]+=1; bad+=[] if ok else [n]
print("builds as itself, on the ground:",r[True],"/",len(T),bad)
# 2. size words move the right extent, in the right direction
r=Counter(); bad=[]
for n in T:
    for w,d in AXES.items():
        s=build(f"a {w} {say(n)}"); 
        if s is None: r["declined"]+=1; continue
        a=np.ptp(bounds(build("a "+say(n))[0]),axis=0); b=np.ptp(bounds(s[0]),axis=0); ok=all(np.sign(round((b-a)[SIZE[o[:-1]]],6))==(1 if o[-1]=="+" else -1) for o in d.split() if o[:-1] in SIZE); r["ok" if ok else "WRONG"]+=1; bad+=[] if ok else [(w,n)]
print("size words:",dict(r),bad[:12])
# 3. color words change the painted parts and nothing else
r=Counter(); bad=[]
for n in T:
    for c in ("red","blue","green","white","black"):
        a,s=build("a "+say(n)),build(f"a {c} {say(n)}"); ok=s is not None and all(m==(c if p in NOUN[n].get("paint",a[0]["material"]) else a[0]["material"][p]) for p,m in s[0]["material"].items()); r[ok]+=1; bad+=[] if ok else [(c,n)]
print("color words:",r[True],"/",sum(r.values()),bad[:12])
# 4. random pairs the captions never mention: never crash; what is placed is placed right
rng=random.Random(0); r=Counter(); bad=[]
for _ in range(6000):
    a,b,m=rng.choice(T),rng.choice(T),rng.choice(["on","next to","in front of","behind","under"]); s=build(f"a {say(a)} {m} a {say(b)}")
    if s is None: r[m,"declined"]+=1; continue
    if len(s)<2: r[m,"worn"]+=1; continue
    (l,h),(p,q)=bounds(s[0]),bounds(s[1]); ok=l[0]>=q[0]-1e-6 if m=="next to" else (h[2]<=p[2]+1e-6 if m=="in front of" else l[2]>=q[2]-1e-6 if m=="behind" else h[1]<=q[1]+1e-6 if m=="under" else (l[1]>=p[1]-1e-6 and l[0]<=q[0] and h[0]>=p[0]))
    r[m,"ok" if ok else "WRONG"]+=1; bad+=[] if ok else [(a,m,b)]
print("random pairs:",{f"{k[0]}: {k[1]}":v for k,v in sorted(r.items())},bad[:15])
# 5. same words, same scene
t=[x for x,*_ in rng.sample(P.rows,300)]; f=lambda x:(lambda s:None if s is None else [(o["kind"],o["at"].round(6).tolist(),str(o["material"])) for o in s])(build(x)); print("repeatable:",sum(f(x)==f(x) for x in t),"/ 300")
# 6. ungrounded feet: any caption phrase where a standing thing floats or sinks
fl=Counter()
for x,n,*_ in P.rows:
    s=build(x)
    if s is None: continue
    for o in s:
        y=bounds(o)[0][1]
        if o["on"] is None and not o.get("wall") and o.get("sink") is None and not(s.env and s.env.get("air")) and o["pose"]!="fly" and not NOUN[o["kind"]].get("aloft") and abs(y)>1 : fl[x]+=n
print("caption phrases with something off the ground:",len(fl),fl.most_common(12))
