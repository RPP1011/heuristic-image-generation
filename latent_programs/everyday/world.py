"""phrase -> learned rewrites (Cawl) -> typed operations -> named objects in a setting -> the repo's scene program.
No LLM and no model when a phrase is turned into a scene. Cost is per noun and per word, never per pair of nouns."""
import itertools, os, re, sys
from collections import defaultdict, Counter
import where
import cv2, numpy as np
import rulelab.rewrite as RW
from rulelab.composition import learn
from seat import MATERIAL as BASE, LIGHT
import furniture, things, beings, stock, settings, stage
MATERIAL={**BASE,**things.COLOR,"orange":([226,122,40],.15),"pink":([236,140,168],.15),"purple":([122,76,158],.15),"silver":([196,200,206],.1),"gold":([206,164,66],.1),"navy":([38,50,84],.2),"charcoal":([58,60,66],.2),"tan":([200,164,116],.4),"rust":([150,82,40],.5),"lime":([150,188,72],.2),"brick":([168,86,66],.6),"stone":([172,166,156],.6),"stone_dark":([140,132,122],.6),"concrete":([184,184,180],.4),"plastic":([214,218,222],.05),"wicker":([186,142,86],.9),"cardboard":([190,150,104],.3),
 "skin_a":([232,186,154],.08),"skin_b":([174,122,86],.08),"skin_c":([112,74,52],.08),"brown_hair":([92,60,38],.8),"dark_hair":([38,30,28],.8),"blond_hair":([214,176,104],.8),"lip":([186,88,84],.05),"leather":([142,88,50],.3),"straw":([220,190,110],.9),"ink":([30,30,32],.1),
 "orange_fur":([212,140,70],.9),"gray_fur":([140,140,146],.9),"chestnut":([134,78,46],.6),"elephant":([138,134,134],.7),"giraffe":([222,186,122],.5),"patch":([150,92,44],.5),"bear":([88,60,42],1.),"pink_skin":([236,176,168],.2),"slate":([96,112,130],.4),"slate_light":([118,134,152],.4),"oak_light":([214,176,122],.8),"pale_gray":([212,214,216],.1),"mirror":([190,212,222],.02),"sky_glass":([168,202,222],.05),"glass_light":([120,140,156],.05),"screen_blue":([72,124,176],.05),"bottle_green":([46,94,62],.05),"fire":([244,130,30],.05),"sun":([252,206,70],.03),"moon":([236,232,214],.3),"amber":([222,152,46],.1),"tea":([196,110,44],.05),"wine":([112,26,46],.1),"beer":([226,160,40],.05),"cloud":([246,248,250],.1),"sea":([62,128,156],.3),"sand":([220,200,158],.5),"terracotta":([190,104,70],.3),"roof":([124,68,58],.6),"barn":([166,44,38],.6),"school":([240,178,32],.1),
 "crust":([206,146,80],.5),"cheese":([246,200,92],.15),"pepperoni":([186,54,38],.2),"toast":([170,108,54],.5),"beef":([122,70,46],.5),"meat":([178,70,56],.3),"sausage":([172,80,50],.15),"tomato":([212,58,40],.08),"icing":([250,240,236],.1),"pink_icing":([244,160,182],.1),"chocolate":([84,50,34],.2),"banana":([246,210,74],.1),"pasta":([240,210,130],.15),"soup":([214,120,46],.1),"chip":([236,190,94],.3),"yolk":([250,176,40],.05),"olive":([118,136,56],.2),"tennis":([204,226,70],.5),
 "bark":([112,84,60],.9),"leaf":([70,118,54],.7),"leaf_light":([98,148,66],.7),"pine":([44,86,58],.7),"pine_light":([62,108,70],.7)}
NOUN=dict(furniture.NOUN)
def noun(fn,mat,paint,rng=None,keep=False,**k):
    """Width, height and depth come from the thing's own extent. Ranges come from real examples where there are any."""
    P=np.vstack([np.vstack(p[1:]) for p in fn()]); lo,hi=P.min(0),P.max(0); size=np.maximum(hi-lo,.1); mid=(lo+hi)/2; mid[1]=0 if keep else lo[1]; mid=mid*(not keep); sp=rng or (lambda a:(.65,1.5,""))
    def parts(v): q=np.array([v["object","width"],v["object","height"],v["object","depth"]])/size; return [(p[0],*((np.asarray(r)-mid)*q for r in p[1:])) for p in (fn(v["look"]) if v.get("look") else fn())]
    return dict(parts=parts,material=dict(mat),paint=paint or list(mat),slots={("object",a):(size[i],size[i]*sp(a)[0],size[i]*sp(a)[1]) for a,i in (("width",0),("height",1),("depth",2))},**{"support":None,"under":None,**k})
for n,f in things.SHAPE.items(): NOUN[n]=noun(f,things.MAT[n],things.PAINT[n],lambda a,n=n:things.spread(n,a))
for n in ("chair","table","lamp"):
    for a in ("width","depth"):
        d=NOUN[n]["slots"]["object",a][0]; l,h,src=things.spread(n,a)
        if src=="data": NOUN[n]["slots"]["object",a]=(d,d*l,d*h)
for n,o in stock.OBJ.items(): NOUN[n]=noun(o["make"],o["mat"],o["paint"],**{k:v for k,v in o.items() if k not in("make","mat","paint")})
for n,(k,m) in beings.PEOPLE.items(): NOUN[n]=noun((lambda extra=None,k=k:beings.person(**{**k,**(extra or {})})),m,["top","bottom"],keep=True,person=True,pose=k.get("pose","stand"),tall=k.get("H",175),**(dict(floats=.03) if any(g in("surfboard","snowboard") for g in k.get("gear",())) else {}))
for n,(k,m) in beings.ANIMAL.items(): NOUN[n]=noun((lambda k=k:beings.fourleg(**k)),m,["coat"],animal=True,back=(k["SH"],k["rl"],k["L"]),tall=k["SH"])
for n,(k,m) in beings.BIRD.items(): NOUN[n]=noun((lambda k=k:beings.bird(**k)),m,["coat","wing"],animal=True,fly=True,floats=.18,tall=30)
for n in settings.SETTING: NOUN[n]=dict(setting=settings.SETTING[n],material={},paint=[],slots={("place","width"):(1,.5,2)},support=None,under=None)
for n in ("chair","stool","bench","toilet"): NOUN[n]["seat"]=True
NOUN["toilet"]["support"]="seat"; NOUN["skateboard"].update(board=True,support="grip"); NOUN["bicycle"].update(perchat=(.50,.93),seat="side"); NOUN["motorcycle"].update(perchat=(.52,.80),seat="side",support="seat"); NOUN["scooter"]["support"]="seat"; NOUN["suitcase"]["inside"]=.5; NOUN["cup"]["inside"]=.55; NOUN["airplane"]["fly"]=True; NOUN["refrigerator"]["perch"]=True; NOUN["car"]["perch"]=True; NOUN["truck"]["perch"]=True; NOUN["truck"]["inside"]=.34
# ---------------------------------------------------------------- words
AXES={"tall":"height+","low":"height-","short":"height-","wide":"width+","narrow":"width-","deep":"depth+","shallow":"depth-","thick":"thickness+","thin":"thickness-","straight":"curve-","long":"width+",
      "large":"width+ depth+ height+","big":"width+ depth+ height+","huge":"width+ depth+ height+ width+ depth+ height+","small":"width- depth- height-","little":"width- depth- height-","tiny":"width- depth- height- width- depth- height-"}
STYLE={"curved":"pattern:pattern_1 curve+","cabriole":"pattern:pattern_2 curve+","tapered":"pattern:pattern_3","turned":"pattern:pattern_4 section:round","round":"section:round","square":"section:square","plain":"pattern:pattern_0"}
COLORS={m:"mat:"+m for m in "walnut steel oak linen painted red blue green yellow white black gray brown cream metal pale_blue teal orange pink purple silver gold navy tan brick stone concrete plastic wicker leather straw glass".split() if m in MATERIAL}|{"wooden":"mat:oak","grey":"mat:gray","golden":"mat:gold","metallic":"mat:metal","snowy":"mat:white","dark":"mat:charcoal","light":"mat:cream"}
PARTS={p for k in NOUN.values() for p in k["material"]}
SAME={k:v for k,v in stock.SAME.items() if k not in NOUN}; VARIANT={"taxi":"new:car mat:yellow","police_car":"new:car mat:navy"}; SAME.pop("taxi",None); SAME["board"]="skateboard"
OTHER=set(AXES)|set(STYLE)|set(COLORS)|PARTS
KEY=lambda n:n+"." if n in OTHER else n                                   # "orange." the fruit, "orange" the color; "seat." the thing, "seat" a part of a chair
LEX={**{p:"@"+p for p in sorted(PARTS)},**STYLE,**AXES}; LEX={**LEX,**{c:o for c,o in COLORS.items()},**{"@"+p:"@"+p for p in PARTS}}
WORDS={**LEX,**{KEY(n):"new:"+n for n in NOUN},**{KEY(a):"new:"+n for a,n in SAME.items()},**{KEY(a):o for a,o in VARIANT.items()}}
ORDER=[["very tall","height+ height+"],["very wide","width+ width+"],["tall chair","new:chair height+"],["walnut @legs","@legs mat:walnut"],
 ["chair with @legs","new:chair @legs"],["stool with @back","new:stool @back"],["a stool","new:stool"],["the bench","new:bench"],["an airplane","new:airplane"],["some bench","new:bench"],
 ["very low stool","new:stool height- height-"],["chair with steel @back","new:chair @back mat:steel"]]
def rank(self,rows):
    """Cawl's vote over every competing pair. The original only votes when exactly two rules compete."""
    votes=defaultdict(Counter)
    for x,y in rows:
        if len(x)>5 or len(x)<2: continue
        s=self.pieces(x)
        for a,b in itertools.combinations(list(self.actions(s)),2):
            if a[1]==b[1]: continue
            p,q=self.reduce(s,a),self.reduce(s,b)
            if (p==y)==(q==y): continue
            if q==y: a,b=b,a
            votes[a[1]][b[1]]+=1
    hot={o for o in votes}|{o for c in votes.values() for o in c}; self.priority={o:0 for o in self.programs}; self.wins={(a,b):votes[a][b]-votes[b][a] for a in hot for b in hot if votes[a][b]>votes[b][a]}
    for _ in hot:
        for a,b in self.wins: self.priority[a]=max(self.priority[a],self.priority[b]+1)
RW.Grammar.rank=rank
LESSONS=[(a.split(),b.split()) for a,b in [*WORDS.items(),*ORDER]]
GRAMMAR=RW.Grammar(LESSONS)
assert all(GRAMMAR.predict(tuple(x))==tuple(y) for x,y in LESSONS)
KNOWN=set(WORDS)|GRAMMAR.silent|{w for p in GRAMMAR.programs for w in p if isinstance(w,str)}
# Markers: what the relation means, and one demonstration of which operand is built first.
T,L=("table","lamp"),("lamp","table"); RELATION={("riding","on","top","of"):("on",T),("riding","on"):("on",T),("on","top","of"):("on",T),("on",):("on",T),("atop",):("on",T),("in","front","of"):("front",T),("inside",):("in",T),("in",):("in",T),("at",):("at",T),("under",):("under",T),("underneath",):("under",T),("beneath",):("under",T),("next","to"):("beside",T),("beside",):("beside",T),("and",):("beside",T),("by",):("beside",T),("near",):("beside",T),("against",):("beside",T),("along",):("beside",T),("around",):("beside",T),("behind",):("behind",T),("above",):("over",T),("over",):("over",T),("through",):("in",T),("across",):("in",T),
 ("holding",):("hold",L),("carrying",):("hold",L),("wearing",):("wear",L),("riding",):("on",T)}
JOIN=learn([("lamp",m,"table",first) for m,(_,first) in RELATION.items()])
POSEWORD={"sitting":"sit","seated":"sit","standing":None,"walking":"walk","lying":"lie","laying":"lie","sleeping":"lie","parked":None,"flying":"fly","running":"walk","hanging":None,"placed":None,"crouching":"crouch","surfing":"surf","skiing":"ski","perched":"sit","grazing":"graze","resting":None,"traveling":None,"driving":None,"moving":None,"floating":None,"located":None}
class Unclear(ValueError): pass
MULTI=sorted([(n.replace("_"," "),n) for n in {*NOUN,*SAME,*VARIANT} if "_" in n],key=lambda x:-len(x[0])); ISNOUN={*NOUN,*SAME,*VARIANT}
def words_of(text):
    text=" "+re.sub(r"[^a-z_ ]"," ",text.lower())+" "
    text=re.sub(r" woods "," forest ",text); text=re.sub(r" rails "," railroad_track ",text)
    for a,n in MULTI: text=re.sub(rf"(?<= ){a}(?= )",n,text)
    return text.split()
def sense(span):
    """Pick the meaning of words that can be a thing, a part or a color, from where they stand."""
    out=[]; head=None; after=False
    for i,w in enumerate(span):
        last=i==len(span)-1 or span[i+1]=="with"
        if w not in KNOWN and w not in ISNOUN and w.endswith("s"): w=next((c for c in (w[:-1],w[:-2],w[:-3]+"y") if c in ISNOUN),w)
        if w=="with": after=True; out.append(w); continue
        base=SAME.get(w,w); parts=NOUN[head]["material"] if head else {}
        if after and w in parts: out.append("@"+w); continue
        if after and w+"s" in parts: out.append("@"+w+"s"); continue
        if w in ISNOUN and (last or w not in OTHER) and not (w in COLORS and not last):
            if not after: head=VARIANT[w].split()[0][4:] if w in VARIANT else base
            out.append(KEY(w))
        else: out.append(w)
    return out
def make(span):
    """One noun phrase -> one object. Every change records the operation that made it."""
    words=tuple(span if isinstance(span,list) else sense(words_of(span)))
    if miss:=[w for w in words if w not in KNOWN]: raise Unclear("unknown word: "+", ".join(m.rstrip(".").replace("_"," ") for m in miss))
    ops=GRAMMAR.predict(words)
    if not ops: raise Unclear(f"no reading for '{' '.join(words)}'")
    if not ops[0].startswith("new:") or sum(o.startswith("new:") for o in ops)!=1: raise Unclear(f"'{' '.join(words)}' must name exactly one thing")
    kind=ops[0][4:]; K=NOUN[kind]; v={k:float(x[0]) for k,x in K["slots"].items()}; C=K.get("choices",{}); v.update({k:c[0] for k,c in C.items()}); mat=dict(K["material"]); scope="object"; why=[]
    for op in ops[1:]:
        if op[0]=="@":
            scope=op[1:]
            if scope not in mat: raise Unclear(f"a {kind} has no {scope}")
            for k,x in K.get("optional",{}).items():
                if k[0]==scope and not v[k]: v[k]=float(x); why.append((op,k,0,x))
        elif op.startswith(("pattern:","section:")):
            prop,val=op.split(":"); keys=[k for k in C if k[1]==prop and scope in ("object",k[0])]
            if not keys: raise Unclear(f"{scope} of a {kind} has no {prop}")
            for k in keys: why.append((op,k,v[k],val)); v[k]=val
        elif op.startswith("mat:"):
            for p in (K.get("paint",mat) if scope=="object" else [scope]): why.append((op,(p,"material"),mat[p],op[4:])); mat[p]=op[4:]
        else:
            prop,sign=op[:-1],op[-1]
            keys=[(scope,prop)] if (scope,prop) in v else [k for k in v if scope=="object" and k[1]==prop]
            if not keys: raise Unclear(f"{scope} of a {kind} has no {prop}")
            for k in keys:
                lo,hi=K["slots"][k][1:]; n=v[k]+.5*((hi if sign=="+" else lo)-v[k]); why.append((op,k,round(v[k],1),round(n,1))); v[k]=n
    return dict(kind=kind,v=v,material=mat,why=why,at=np.zeros(3),on=None,yaw=0.,pose=None,link=set())
def turned(P,a):
    a=np.radians(a); return P@np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
def local(o):
    key=(o["pose"],o["yaw"],repr(o["v"].get("look")),o.get("opened"))
    if o.get("cache",(None,))[0]!=key:
        K=NOUN[o["kind"]]; v=dict(o["v"]); p=o["pose"]
        if p and K.get("person"): v["look"]={**v.get("look",{}),"pose":"stand" if p in("lie","fly","graze") else p}
        P=[(n,*(np.asarray(r,float) for r in R)) for n,*R in (beings.bird(**beings.BIRD[o["kind"]][0]|dict(fly=True)) if p=="fly" and o["kind"] in beings.BIRD else beings.fourleg(**beings.ANIMAL[o["kind"]][0]|dict(pose=p)) if p in("sit","lie","graze") and o["kind"] in beings.ANIMAL else K["open"]() if o.get("opened") else K["parts"](v))]
        if p=="lie" and K.get("person"): P=[(n,*(np.c_[r[:,1]-.5*K["tall"],r[:,0]*0+.07*K["tall"]-r[:,2],r[:,0]] for r in R)) for n,*R in P]
        if o["yaw"]: P=[(n,*(turned(r,o["yaw"]) for r in R)) for n,*R in P]
        o["cache"]=(key,P)
    return o["cache"][1]
def bounds(o): P=np.vstack([np.vstack(b[1:]) for b in local(o)])+o["at"]; return P.min(0),P.max(0)
def face(o,name):
    b=next(b for b in local(o) if b[0].rstrip("*^~%$")==name); P=np.vstack(b[1:])+o["at"]; return P.min(0),P.max(0)
def hits(p,q,slack=.5):
    (a,b),(c,d)=bounds(p),bounds(q)
    if not (np.minimum(b,d)-np.maximum(a,c)>slack).all(): return False
    B=[[(np.vstack(k[1:]).min(0)+o["at"],np.vstack(k[1:]).max(0)+o["at"]) for k in local(o)] for o in (p,q)]
    return any((np.minimum(b,d)-np.maximum(a,c)>slack).all() for a,b in B[0] for c,d in B[1])
def name(o): return o["kind"].replace("_"," ")
def stand(o): lo,_=bounds(o); o["at"][1]-=lo[1]-(o["on"][0]["at"][1] if o["on"] and False else 0)
def top_of(h,o):
    """Where something can rest on this, and how much room there is."""
    K=NOUN[h["kind"]]; lo,hi=bounds(h)
    if K.get("support"): a,b=face(h,K["support"]); return a,b,"surface"
    if K.get("perchat"): x,y=K["perchat"]; c=lo+(hi-lo)*[x,y,.5]; return c-[14,2,9],c+[14,0,9],"seat"
    if K.get("back"): SH,rl,Lb=K["back"]; k=(hi-lo)/np.maximum(hi-lo,1e-6); s=h["v"]["object","height"]/K["slots"]["object","height"][0]; c=h["at"].copy(); return c+[-Lb*.25,SH*s-6,-rl],c+[Lb*.3,SH*s-1,rl],"back"
    if K.get("person"): return np.array([h["at"][0]-9,hi[1]-3,h["at"][2]-9]),np.array([h["at"][0]+9,hi[1]-1,h["at"][2]+9]),"head"
    return lo,hi,"top"
LOOSE=False
def relate(rel,host,o):
    """Every rule here uses measured extents and a few traits. None mentions a noun or a pair."""
    H,K=NOUN[host["kind"]],NOUN[o["kind"]]; (a,b),(lo,hi)=bounds(host),bounds(o); size=hi-lo; c=(a+b)/2; hs=b-a; gap=max(6,.06*max(hs[0],size[0])); o["link"].add(id(host)); host["link"].add(id(o))
    if rel in("hold","wear") and not H.get("person"): rel="on"
    if rel=="at": rel="beside"
    if rel in("in","on") and K.get("person") and H.get("wear") and rel=="in": rel="wear"; host,o=o,host; H,K=K,H
    if rel=="wear":
        w=K.get("wear")
        if not w: raise Unclear(f"a {name(o)} cannot be worn")
        host["v"]["look"]={**host["v"].get("look",{}),**w}; m=next(iter(o["material"])); tgt="hat" if "hat" in w else "top" if "top" in w else "bottom"; host["material"][tgt]=o["material"][m]; o["worn"]=True
        if "bottom" in w and w["bottom"] in("dress",): host["material"]["bottom"]=o["material"][m]
        if o["kind"]=="wet_suit": host["material"]["bottom"]=o["material"][m]
        return
    if rel=="hold":
        t=H["tall"]; k=max(size)/t; x=host["at"]+np.array([.19*t,.46*t,-.20*t]); big=k>.45
        if K.get("canopy"): o["at"]=x+np.array([-.02*t,.16*t,0])-[0,lo[1],0]
        elif K.get("fly") and not K.get("animal") and size[1]>40: o["at"]=host["at"]+np.array([.75*t,1.25*t,0])
        elif big and size[0]>size[1]*2:                                                # long flat things are held upright at the side
            o["upright"]=True; o["at"]=host["at"]+np.array([.30*t,0,-.06*t])
        else: o["at"]=x-(lo+hi)/2+(o["at"]*0); host["pose"]=host["pose"]
        o["on"]=(host,None); return
    if rel=="beside":
        o["at"]=np.array([b[0]+gap+size[0]/2-(lo+hi)[0]/2+o["at"][0],host["at"][1]+(o["at"][1]-lo[1]),host["at"][2]]); o["on"]=host["on"]; o["air"]=host.get("air"); return
    if rel in("front","behind"):
        d=size[2]/2+hs[2]/2+gap; o["at"]=np.array([c[0]+(.30*hs[0] if rel=="front" else -.45*hs[0])-(lo+hi)[0]/2+o["at"][0],host["at"][1]+(o["at"][1]-lo[1]),c[2]+(-d if rel=="front" else d)-(lo+hi)[2]/2+o["at"][2]]); o["on"]=host["on"]; return
    if rel=="over": o["at"]=np.array([c[0],b[1]+max(.25*hs[1],8)-lo[1]+o["at"][1],c[2]]); o["on"]=(host,None); return
    if rel=="under":
        if H.get("under") and K.get("animal") and size[1]>face(host,H["under"])[0][1]-host["at"][1]: o["pose"]="lie"; o["yaw"]=0.; grounded(o); lo,hi=bounds(o); size=hi-lo
        u=H.get("under"); clear=face(host,u)[0][1]-host["at"][1] if u else (.62*hs[1] if H.get("canopy") or H.get("fly") else 0)
        o["at"]=host["at"]+[0,o["at"][1]-lo[1],0]
        if H.get("canopy") and not u and size[1]>clear: host["at"]=host["at"]+[.12*size[0],size[1]*1.02-.60*hs[1],0]
        elif u: 
            if size[1]>clear: raise Unclear(f"the {name(o)} is too tall to fit under the {name(host)}")
        elif size[1]>clear: host["at"]=host["at"]+[0,size[1]+2,0]; host["on"]=(o,None) if not host["on"] else host["on"]
        elif H.get("canopy"): o["at"]=o["at"]+[.16*hs[0],0,-.12*hs[2]]
        return
    if rel=="on" and K.get("person") and (H.get("seat") or H.get("perchat") or H.get("back")) and o["pose"] not in("lie",):
        a,b,how=top_of(host,o); side=H.get("seat")=="side" or how=="back"; o["pose"]="ride" if side else "sit"; o["yaw"]=-90. if side else 0.; r=b-a; x=(a[0]+b[0])/2+H.get("seatx",0); o["at"]=np.array([x,b[1]-.01*K["tall"],(a[2]+b[2])/2+(0 if side else -.05*r[2])]); o["on"]=(host,None)
        while not side and r[2]>95: o["at"][2]=a[2]+.16*K["tall"]; break
        return
    if rel=="on" and K.get("person") and H.get("board"): a,b,_=top_of(host,o); o["pose"]="surf"; o["at"]=np.array([c[0],(b[1] if H.get("support") else a[1]+min(hs[1],7)),c[2]]); o["on"]=(host,None); return
    if rel=="on" and o["pose"]=="lie": a,b,_=top_of(host,o); o["yaw"]=90. if b[2]-a[2]>b[0]-a[0] else 0.; o["at"]=np.array([(a[0]+b[0])/2,b[1],(a[2]+b[2])/2]); o["on"]=(host,None); return
    if rel=="on" and K.get("hang") and hs[1]>1.6*size[1] and not H.get("support"): o["at"]=np.array([c[0],a[1]+.62*hs[1]-size[1]/2,a[2]-size[2]/2-.5]); o["on"]=(host,None); return
    if rel=="on":
        a,b,how=top_of(host,o); room=b-a; where="top" if not H.get("support") else H["support"]
        if K.get("wear") and H.get("person"): return relate("wear",host,o)
        k=max(size[0]/max(room[0],1e-6),size[2]/max(room[2],1e-6))
        if k>2.4 and how=="surface" and not H.get("perch"): raise Unclear(f"the {name(o)} ({size[0]:.0f}x{size[2]:.0f} cm) is bigger than the {name(host)} ({room[0]:.0f}x{room[2]:.0f} cm)")
        if how=="top" and not(H.get("perch") or size.max()<1.6*hs[[0,2]].max()): raise Unclear(f"the {name(o)} is too big to rest on the {name(host)}")
        drop=0
        if how=="top":                                                            # rest on the highest part under the middle
            best=b[1]; mid=(a+b)/2
            tops=[(np.vstack(p[1:])+host["at"]) for p in local(host)]; over=[q[:,1].max() for q in tops if q[:,0].min()<=mid[0]<=q[:,0].max() and q[:,2].min()<=mid[2]<=q[:,2].max()]; best=max(over) if over else best; b=np.array([b[0],best,b[2]])
        o["at"]=np.array([(a[0]+b[0])/2,b[1]+(o["at"][1]-lo[1])-drop,(a[2]+b[2])/2]); o["on"]=(host,where if how=="surface" else None)
        if how=="surface" and k>.95 and 0<bounds(host)[1][1]-b[1]<.12*hs.max() and not H.get("back"): o["at"][1]+=bounds(host)[1][1]-b[1]      # wider than a dish: it rests on the rim
        if how=="surface":
            for step in np.linspace(0,.35,15):
                o["at"][2]=(a[2]+b[2])/2-step*room[2]
                if not hits(host,o): break
        return
    if rel=="in":
        if K.get("person") and H.get("seat") and not H.get("animal"): return relate("on",host,o)
        if H.get("inside") is None and H.get("floats") is None and (H.get("seat") or (H.get("support") and not H.get("under"))) and hs[1]<130: return relate("on",host,o)
        if H.get("open"): host["opened"]=True
        f=H.get("inside"); y=a[1]+(f if f is not None else .30)*hs[1]; k=min(1.,1.5*hs[0]/size[0],1.8*hs[2]/size[2]) if f is not None else 1.
        if f is not None: 
            if K.get("person") and H.get("floats") is not None: o["pose"]="sit"; y=a[1]+.42*hs[1]; 
            o["scale"]=k; o["at"]=np.array([c[0],y+(o["at"][1]-lo[1])*k,c[2]])
        elif H.get("perchy"): o["at"]=np.array([c[0]+.1*hs[0],a[1]+H["perchy"]*hs[1]-lo[1],a[2]+.12*hs[2]])
        elif not LOOSE and not any(H.get(k) for k in("hang","canopy","perchy")): raise Unclear(f"nothing can be put inside a {name(host)} yet")
        elif size.max()<.8*hs.max(): o["at"]=np.array([c[0],y+(o["at"][1]-lo[1]),a[2]-.3*size[2]])
        else: o["at"]=np.array([c[0],o["at"][1]-lo[1]+host["at"][1],a[2]-.5*size[2]-2])
        o["on"]=(host,None); return
def scene(text):
    words=words_of(text); spans=[[]]; marks=[]; i=0; pose={}
    while i<len(words):
        m=next((m for m in RELATION if tuple(words[i:i+len(m)])==m),None)
        if words[i]=="flying" and i+1<len(words) and words[i+1] in ISNOUN and spans[-1]: marks.append(("holding",)); spans.append([]); i+=1; continue
        if words[i] in POSEWORD and words[i] not in ISNOUN: pose[len(spans)-1]=POSEWORD[words[i]]; i+=1; continue
        if words[i]=="with" and spans[-1]:                                  # "man with umbrella" holds it; "chair with legs" has them
            rest=[w for w in words[i+1:]]; nx=next((w for w in rest if w in ISNOUN or w in PARTS or w+"s" in PARTS),None); hd=next((SAME.get(w,w) for w in spans[-1] if SAME.get(w,w) in NOUN),None)
            if nx and hd and nx not in NOUN[hd]["material"] and nx+"s" not in NOUN[hd]["material"] and nx in ISNOUN: m=("holding",) if NOUN[hd].get("person") else ("next","to") ; marks.append(m); spans.append([]); i+=1; continue
        if m and spans[-1]: marks.append(m); spans.append([]); i+=len(m)
        else: spans[-1].append(words[i]); i+=1
    if not spans[-1]: raise Unclear("the phrase stops early")
    spans=[[("corral" if x=="pen" and i and marks[i-1] in(("in",),("inside",)) else x) for x in s] for i,s in enumerate(spans)]   # inside a pen: animals, not ink
    if any("board" in s for s in spans):                                  # "board" alone: the place says which one
        G=[NOUN[SAME.get(x,x)]["setting"] for s in spans for x in s if SAME.get(x,x) in NOUN and NOUN[SAME.get(x,x)].get("setting")]; sea=any(g.get("float") or g["ground"]==settings.G["sand"] for g in G); ice=any(g["ground"]==settings.G["snow"] for g in G)
        spans=[[("surfboard" if sea else "snowboard" if ice else "skateboard") if x=="board" else x for x in s] for s in spans]
    objs=[make(sense(s)) for s in spans]
    for i,p in pose.items(): objs[i]["pose"]=p
    place=[i for i,o in enumerate(objs) if NOUN[o["kind"]].get("setting")]; links=[]; via=None
    for i,m in enumerate(marks):
        if i in place or i+1 in place: via=RELATION[m][0] if i+1 in place else via; continue
        pair=(objs[i],objs[i+1]); a,b=(pair[j] for j in JOIN[m].order()); links.append((RELATION[m][0],a,b))
    env=merge([NOUN[objs[i]["kind"]]["setting"] for i in place]) if place else None; things_=[o for i,o in enumerate(objs) if i not in place]
    for o in things_: grounded(o)
    child=[id(b) for _,_,b in links]
    if len(set(child))<len(child): raise Unclear("one thing is placed twice")
    placed={id(o) for o in things_}-set(child); todo=links[:]
    while todo:
        l=next(l for l in todo if id(l[1]) in placed); relate(*l); placed.add(id(l[2])); todo.remove(l)
    things_=[o for o in things_ if not o.get("worn")]
    for o in list(things_):                                               # sitting needs something to sit on: a chair at a table, else the ground
        if NOUN[o["kind"]].get("person") and o["pose"]=="sit" and o["on"] is None:
            if any(NOUN[q["kind"]].get("under") and id(q) in o["link"] for q in things_): q=make(["chair"]); q["at"]=o["at"]*[1,0,1]; grounded(q); relate("on",q,o); things_.append(q); q["link"]|={id(z) for z in things_}
            else: o["pose"]="floor"; grounded(o)
    for i,p in enumerate(things_):                                        # unrelated things never share space: slide the later one aside
        for q in things_[:i]:
            if id(q) in p["link"] or id(p) in q["link"]: continue
            for _ in range(12):
                if not hits(q,p): break
                p["at"][0]+=.12*(bounds(p)[1]-bounds(p)[0])[0]+4
    for o in things_:
        K=NOUN[o["kind"]]
        if env and o["on"] is None:
            if K.get("hang") and env.get("wall") is not None: o["at"][1]=125; o["at"][2]=env["depth"]-6; o["wall"]=True
            elif (via=="over" or o["pose"]=="fly" or K.get("aloft")) and not env.get("air"): h=bounds(o); o["at"][1]+=(2.6 if K.get("aloft") else 1.1)*(h[1]-h[0]).max()+40
            elif env.get("float") and via in("in","on","at",None): h=bounds(o); o["sink"]=(h[1]-h[0])[1]*(K["floats"] if K.get("floats") is not None else .48 if K.get("person") or K.get("animal") else .22 if max(h[1]-h[0])>60 else .1)
    return Scene(things_,env)
class Scene(list):
    def __init__(s,o,env): super().__init__(o); s.env=env
def merge(E):
    """Two places: the first is where things stand, the second is what is around it."""
    a=E[0]
    for b in E[1:]:
        if b.get("wall") is not None: a={**b,"ground":a.get("ground") or b["ground"]} if a.get("wall") is None and a.get("ground") else b
        elif a.get("wall") is not None: pass
        elif a.get("ground") is None: a=b
        else: a={**a,"ground":b["ground"] if b.get("ground")==settings.G["snow"] else a["ground"],"sky":b["sky"],"hills":b["hills"] or a["hills"],"props":[*a["props"],*[p for p in b["props"] if p[2]>500 or p[0]=="raindrops"]]}
    return a
def grounded(o):
    lo,_=bounds(o); o["at"]=o["at"]-[0,lo[1],0]
# ---------------------------------------------------------------- expansion
def rings_of(o):
    for n,*R in local(o):
        if o.get("scale",1)!=1: R=[r*o["scale"] for r in R]
        if o.get("upright"): lo=min(np.vstack(p[1:])[:,0].min() for p in local(o)); R=[np.c_[r[:,1],r[:,0]-lo,r[:,2]] for r in R]
        R=[r+o["at"] for r in R]
        if o.get("sink") is not None: R=[np.c_[r[:,0],np.maximum(r[:,1]-o["sink"],0),r[:,2]] for r in R]; 
        if o.get("sink") is not None and max(r[:,1].max() for r in R)<=1e-6: continue
        yield n.rstrip("*^~%$"),R,o["material"][n.rstrip("*^~%$").split("_")[0]],n[-1] if n[-1] in "*^~%$" else "-"
PROP={}
def prop(phrase):
    if phrase not in PROP: o=make(phrase); grounded(o); PROP[phrase]=o
    return PROP[phrase]
def expand(objs,turn=None,room=True):
    env=getattr(objs,"env",None); items=[]; given=turn is not None
    for i,o in enumerate(objs): items+=[(f"o{i}_{n}",R,m,s,i) for n,R,m,s in rings_of(o)]
    people=objs and all(NOUN[o["kind"]].get("person") or o["on"] for o in objs); turn=turn if given else 18 if people else 28
    if env: turn=turn if given else 14 if people else 22
    if items:
        main=[it for it in items if not objs[it[4]].get("wall")] or items; V=np.vstack([np.vstack(it[1]) for it in main]); mid=(V.min(0)+V.max(0))/2; R=max(np.linalg.norm(V-mid,axis=1).max(),.5); half=R
    else: mid=np.zeros(3); R=half=0
    sub=max(np.linalg.norm(np.subtract(*bounds(objs[0])))/2,.5) if items else 0       # the thing the phrase is about
    if items and not env and objs[0]["on"] is not None and sub<.24*R: q=sum(bounds(objs[0]))/2; R=max(3.2*sub,.34*R); mid=q*[.85,1,.85]+mid*[.15,0,.15]-[0,.22*R,0]; half=R
    if env:
        vr,vy=env["view"]; R=max(R*1.12,min(.40*vr,max(3.2*R,.16*vr)),env.get("least",0)) if items else vr; mid=mid if items else np.array([0,vy,0.]); 
        if items and R>half*1.3: mid=mid+[0,.18*(R-half),0]
        pitch=.0 if env.get("air") else .17 if env.get("wall") is not None else -.13 if items and any(o.get("on") is None and o["at"][1]>120 and not o.get("wall") for o in objs) and mid[1]>100 else .115
    elif items and (half<50 and mid[1]>40 or any(o.get("opened") for o in objs)): pitch=.46
    else:
        pitch=.29 if not(items and mid[1]*2>150) else .16
        if items and len(objs)==1:                                        # flat or thin things are seen from above
            q=V.max(0)-V.min(0); w,l=sorted((q[0],q[2])); pitch=.80 if (q[1]<.16*w or q[1]<.14*l) and l<160 else .62 if q[1]<.5*w and l<420 else pitch
    cam=stage.Camera(mid,R,turn,pitch); e=dict(env) if env else dict(blank=True) if not room else dict(wall=[216,210,198],ground=settings.G["hardwood"],depth=1.05*R+20,props=[],studio=True)
    if env and items: push=max(0,half*.95-90); e["depth"]=e.get("depth",0)+push if e.get("wall") is not None else 0; e["props"]=[(p[0],p[1],p[2]+push,*p[3:]) for p in env["props"]]
    if env and env.get("dark"): pass
    k=len(objs)
    for q in e.get("props",()):
        n,X,Z,a,*Y=q; o=prop(n); k+=1
        if env.get("wall") is not None and NOUN[o["kind"]].get("hang"): Z=e["depth"]-7
        for m,Rg,mt,s in rings_of(o): items.append((f"p{k}_{m}",[cam.world(turned(r,a)+[X,(Y[0] if Y else 0),Z]) for r in Rg],mt,s,k))
    out=stage.draw(items,cam,e,MATERIAL,LIGHT); sf=out["surfaces"]
    for i,o in enumerate(objs):
        if o.get("wall") or o.get("sink") is not None or (o["at"][1]>25 and o["on"] is None): continue
        lo,hi=bounds(o)
        if o["on"] is None: stage.shadow(sf,"floor",cam,lo,hi,0,f"under_{i}")
        elif o["on"][1]: j=next((j for j,q in enumerate(objs) if q is o["on"][0]),None); stage.shadow(sf,f"o{j}_{o['on'][1]}.top",cam,lo,hi,o["at"][1],f"under_{i}") if j is not None else None
    for n,X,Z,a,*Y in e.get("props",()):
        if not Y and Z<1200 and not e.get("float"): lo,hi=bounds(prop(n)); w=cam.world([[X,0,Z]])[0]; stage.shadow(sf,"floor",cam,lo*[1,0,1]+w,hi*[1,0,1]+w,0,f"prop_{n}_{X}".replace(" ","_"),(-38,-34,-30))
    return out
def image(text,size=512,turn=None,room=True):
    from tabby.program import signal
    return signal(expand(scene(text),turn,room),size=size).round().astype("u1")
if __name__=="__main__":
    t=sys.argv[1]; out=sys.argv[2] if len(sys.argv)>2 else "out.png"
    try:
        for o in scene(t): print(o["kind"],"at",o["at"].round(1).tolist(),o["why"])
        cv2.imwrite(out,image(t,768)[...,::-1])
    except Unclear as e: print("declined:",e); sys.exit(1)
