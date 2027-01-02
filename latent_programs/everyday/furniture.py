"""The first furniture nouns: slots per part, shared leg patterns."""
import itertools, numpy as np
from seat import quad
from sweep import PATTERN, ring, sweep
FORM=tuple(PATTERN); CUT=("square","round")
def choice(*parts,section=()): return {**{(p,"pattern"):FORM for p in parts},**{(p,"section"):CUT for p in (*parts,*section)}}
MATERIAL={}
def box(n,x0,x1,y0,y1,z0,z1): return (n,quad(x0,x1,z0,z1,y0),quad(x0,x1,z0,z1,y1))
def legs(w,d,h,v,inset=1):
    """Every leg is one shared pattern, leaning out from its corner."""
    k=v["legs","thickness"]
    return [(f"legs_{i}",*sweep(v["legs","pattern"],(sx*(w/2*inset-k/2),0,sz*(d/2*inset-k/2)),h,k,k,(sx,sz),v["legs","curve"],v["legs","section"])) for i,(sx,sz) in enumerate(itertools.product((-1,1),(-1,1)))]
def slab(n,w,d,y0,y1,section): return (n,*sweep("pattern_0",(0,y0,0),y1-y0,w,d,section=section))
INSET={"square":1,"round":.72}                            # legs stay under a round top
def seat_parts(v):
    w,d,h,t,k,b=v["object","width"],v["object","depth"],v["object","height"],v["seat","thickness"],v["legs","thickness"],v["back","height"]
    c=v.get(("seat","section"),"square"); o=legs(w,d,h-t,v,INSET[c])+[slab("seat",w,d,h-t,h,c)]
    if b:
        o+=[box("back_l",-w/2,-w/2+k,h,h+b-7,d/2-k,d/2),box("back_r",w/2-k,w/2,h,h+b-7,d/2-k,d/2),box("back_rail",-w/2,w/2,h+b-7,h+b,d/2-k,d/2)]
        o+=[box(f"back_s{i}",x-2,x+2,h,h+b-7,d/2-k,d/2-k/2) for i,x in enumerate(np.linspace(-w/2,w/2,6)[1:-1])]
    return o
def table_parts(v):
    w,d,h,t,k=v["object","width"],v["object","depth"],v["object","height"],v["top","thickness"],v["legs","thickness"]
    c=v["top","section"]; return legs(w-4,d-4,h-t,v,INSET[c])+[slab("top",w,d,h-t,h,c)]
def lamp_parts(v):
    w,d,h,t,s=v["object","width"],v["object","depth"],v["object","height"],v["pole","thickness"],v["shade","height"]
    b=min(w,d)*.6; c=lambda p:v[p,"section"]
    return [slab("base",b,b,0,3,c("base")),("pole",*sweep(v["pole","pattern"],(0,3,0),h-s-3,t,t,(1,0),v["pole","curve"],c("pole"))),
            ("shade",ring(w,d,c("shade"))+[0,h-s,0],ring(w*.68,d*.68,c("shade"))+[0,h,0])]
def shelf_parts(v):
    w,d,h,t,n=v["object","width"],v["object","depth"],v["object","height"],v["boards","thickness"],4
    return [box("sides_l",-w/2,-w/2+t,0,h-t,-d/2,d/2),box("sides_r",w/2-t,w/2,0,h-t,-d/2,d/2)]+[box(f"boards_{i}",-w/2+t*(i<n-1),w/2-t*(i<n-1),y,y+t,-d/2,d/2) for i,y in enumerate(np.linspace(6,h-t,n))]
def seat_noun(w,d,h,b,section=()): return dict(choices=choice("legs",section=section),parts=seat_parts,support="seat",under="seat",material=dict(legs="oak",seat="linen",back="oak"),optional={("back","height"):40},
    slots={("object","width"):w,("object","depth"):d,("object","height"):h,("back","height"):b,("seat","thickness"):(5,2,14),("legs","thickness"):(4,2,8),("legs","curve"):(0,0,20)})
NOUN={
 "chair":seat_noun((46,38,72),(44,36,60),(45,30,62),(46,25,90)),
 "stool":seat_noun((36,26,56),(36,26,56),(60,36,82),(0,0,60),("seat",)),
 "bench":seat_noun((120,90,190),(40,30,60),(45,32,60),(0,0,80)),
 "table":dict(choices=choice("legs",section=("top",)),parts=table_parts,support="top",under="top",material=dict(legs="oak",top="oak"),slots={("object","width"):(120,60,220),("object","depth"):(75,45,110),("object","height"):(74,40,108),("top","thickness"):(4,2,12),("legs","thickness"):(6,3,14),("legs","curve"):(0,0,30)}),
 "lamp":dict(choices=choice("pole",section=("base","shade")),parts=lamp_parts,support=None,under=None,material=dict(base="steel",pole="steel",shade="linen"),slots={("object","width"):(30,18,60),("object","depth"):(30,18,60),("object","height"):(52,28,175),("pole","thickness"):(2.5,1,8),("pole","curve"):(0,0,14),("shade","height"):(20,12,40)}),
 "shelf":dict(parts=shelf_parts,support="boards_3",under=None,material=dict(sides="oak",boards="oak"),slots={("object","width"):(80,45,160),("object","depth"):(30,20,50),("object","height"):(120,60,210),("boards","thickness"):(3,1.5,8)}),
}
