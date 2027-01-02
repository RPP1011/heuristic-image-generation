"""One jointed person and one jointed four-legged body. Every being below is settings on a template. People face -z, animals face -x."""
import numpy as np
from things import ball,rod,prism,plate,block,disc,tube,loop
def smooth(P,n=4):
    P=np.array(P,float); Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); t=np.linspace(0,1,n,endpoint=False)[:,None]; out=[]
    for a,b,c,d in zip(Q,Q[1:],Q[2:],Q[3:]): out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    return np.vstack([*out,P[-1:]])
def worm(n,pts,k=14,ref=(0,0,1),fine=4,end="%"):
    """A body along a path. Each point: x,y,z, radius in the plane of the path, radius across it."""
    P=smooth([p if len(p)==5 else (*p,p[3]) for p in pts],fine) if len(pts)>2 else np.array([p if len(p)==5 else (*p,p[3]) for p in pts],float); c=P[:,:3]; r=np.maximum(P[:,3:],.05); T=np.gradient(c,axis=0); T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-9); s=np.arange(k)*2*np.pi/k; R=[]
    for q,t,(a,b) in zip(c,T,r):
        f=np.array(ref,float)
        if np.linalg.norm(t)<.5: t=np.array([0,1.,0])
        if abs(t@f)>.93: f=np.array([1.,0,0])
        u=np.cross(t,f); u/=max(np.linalg.norm(u),1e-9); v=np.cross(t,u); R.append(q+a*np.cos(s)[:,None]*u+b*np.sin(s)[:,None]*v)
    return (n+end,*R)
def cap(n,c,r,end="%"):
    """Egg shape, upright."""
    t=np.linspace(-.97,.97,7); return worm(n,[(c[0],c[1]+q*r[1],c[2],r[0]*np.sqrt(1-q*q),r[2]*np.sqrt(1-q*q)) for q in t],fine=1,end=end)
# ---- poses: fractions of body height. hip, neck, then (knee, ankle) and (elbow, wrist) for the left (-x) and right (+x).
POSE=dict(
 stand=dict(hip=(0,.52,0),neck=(0,.83,0),legs=[((-.05,.28,-.012),(-.058,.035,0)),((.05,.28,-.012),(.058,.035,0))],arms=[((-.148,.66,.015),(-.152,.50,-.03)),((.148,.66,.015),(.152,.50,-.03))]),
 walk=dict(hip=(0,.52,0),neck=(0,.83,-.01),legs=[((-.05,.29,-.075),(-.05,.05,-.115)),((.05,.28,.02),(.05,.07,.13))],arms=[((-.14,.66,.05),(-.14,.52,.04)),((.14,.66,-.05),(.14,.55,-.14))]),
 sit=dict(hip=(0,.055,0),neck=(0,.365,.01),legs=[((-.06,.055,-.235),(-.06,-.20,-.245)),((.06,.055,-.235),(.06,-.20,-.245))],arms=[((-.145,.20,-.02),(-.085,.105,-.15)),((.145,.20,-.02),(.085,.105,-.15))]),
 floor=dict(hip=(0,.06,0),neck=(0,.36,-.02),legs=[((-.13,.17,-.15),(-.03,.035,-.24)),((.13,.17,-.15),(.05,.035,-.22))],arms=[((-.145,.20,-.06),(-.10,.16,-.17)),((.145,.20,-.06),(.10,.16,-.17))]),
 ride=dict(hip=(0,.05,.03),neck=(0,.34,-.07),legs=[((-.095,-.03,-.18),(-.085,-.24,-.07)),((.095,-.01,-.17),(.085,-.21,-.08))],arms=[((-.15,.22,-.15),(-.12,.17,-.29)),((.15,.22,-.15),(.12,.17,-.29))]),
 surf=dict(hip=(0,.36,.02),neck=(-.05,.63,-.05),legs=[((-.15,.22,-.06),(-.19,.035,0)),((.13,.20,-.07),(.18,.035,0))],arms=[((-.20,.55,-.06),(-.33,.55,-.08)),((.11,.55,-.02),(.24,.60,.02))]),
 ski=dict(hip=(0,.44,.05),neck=(0,.72,-.07),legs=[((-.055,.27,-.075),(-.055,.04,0)),((.055,.27,-.075),(.055,.04,0))],arms=[((-.16,.58,-.02),(-.17,.49,-.15)),((.16,.58,-.02),(.17,.49,-.15))]),
 swing=dict(hip=(0,.49,0),neck=(.01,.79,-.03),legs=[((-.10,.28,-.06),(-.15,.035,-.04)),((.09,.27,.01),(.15,.035,.05))],arms=[((-.17,.68,-.08),(-.22,.62,-.19)),((.17,.69,-.03),(.27,.72,-.10))]),
 bat=dict(hip=(0,.47,0),neck=(0,.77,-.03),legs=[((-.11,.27,-.04),(-.15,.035,0)),((.11,.27,-.04),(.15,.035,0))],arms=[((-.12,.66,-.13),(.06,.71,-.15)),((.18,.66,-.02),(.09,.74,-.11))]),
 crouch=dict(hip=(0,.20,.05),neck=(0,.48,-.06),legs=[((-.13,.25,-.13),(-.11,.035,-.02)),((.13,.25,-.13),(.11,.035,-.02))],arms=[((-.15,.33,-.12),(-.06,.33,-.24)),((.15,.33,-.05),(.12,.20,-.12))]),
 throw=dict(hip=(0,.50,0),neck=(-.02,.79,-.04),legs=[((-.07,.38,-.17),(-.08,.17,-.20)),((.05,.27,-.01),(.06,.035,.04))],arms=[((-.17,.72,-.07),(-.20,.70,-.20)),((.16,.78,.07),(.15,.94,.08))]),
 reach=dict(hip=(0,.52,0),neck=(0,.83,0),legs=[((-.06,.28,-.012),(-.075,.035,0)),((.06,.28,-.012),(.075,.035,0))],arms=[((-.148,.66,.0),(-.13,.60,-.14)),((.16,.88,-.02),(.15,1.03,-.07))]))
def person(H=175,pose="stand",female=False,wide=1.,head=1.,top="long",bottom="trousers",hair="short",hat=None,gear=(),face=True,bald=False):
    p=POSE[pose]; h=lambda q:np.array(q,float)*H; w=wide; o=[]; hip,nk=h(p["hip"]),h(p["neck"]); up=(nk-hip)/np.linalg.norm(nk-hip); S=.113*H*w*(.9 if female else 1); mid=lambda a,b,t:a+(b-a)*t; pt=lambda c,a,b=None:(*c,a*H*w,(b if b is not None else a)*H*w)
    sh=[nk-up*.028*H+np.array([s*S,0,0]) for s in (-1,1)]; side=np.array([1,0,0]); dress=bottom=="dress"; arm="skin" if top in("none","strap") else "top"
    for i,s in enumerate((-1,1)):                                         # legs
        a=hip+np.array([s*.046*H*w,-.005*H,0]); k,f=h(p["legs"][i][0]),h(p["legs"][i][1]); long=bottom=="trousers"; lo=.030 if long else .024
        if bottom in("trousers","shorts"): o.append(worm(f"bottom_l{i}",[pt(a,.052),pt(mid(a,k,.5),.047),pt(k,.036 if long else .045)]+([pt(mid(k,f,.5),.033),pt(f+[0,.012*H,0],.029)] if long else [])))
        if not long: o.append(worm(f"skin_l{i}",[pt(a,.046),pt(mid(a,k,.6),.038),pt(k,.029),pt(mid(k,f,.35),.029),pt(f,.017)]))
        o.append(worm(f"shoes_{i}",[(f[0]+s*.004*H,f[1]-.012*H,f[2]+.022*H,.021*H,.022*H),(f[0]+s*.006*H,f[1]-.016*H,f[2]-.03*H,.018*H,.026*H),(f[0]+s*.009*H,f[1]-.022*H,f[2]-.078*H,.012*H,.023*H)],ref=(1,0,0)))
    if bottom in("skirt","dress"):
        kn=(h(p["legs"][0][0])+h(p["legs"][1][0]))/2; e=mid(hip,kn,.95); o.append(worm("top_skirt" if dress else "bottom_skirt",[pt(hip+up*.07*H,.068,.055),pt(hip,.088,.068),pt(mid(hip,e,.5),.10,.082),pt(e,.118,.10)]))
    wa=.064 if female else .076; chest=.088 if female else .099; B="skin" if top in("none","bra") else "top"
    o.append(worm(B+"_torso",[pt(hip-up*.02*H,.078,.055),pt(hip+up*.03*H,.084,.060),pt(mid(hip,nk,.42),wa,.052),pt(mid(hip,nk,.72),chest,.064),pt(nk-up*.035*H,.098 if not female else .086,.046),pt(nk-up*.005*H,.042,.036)]))
    if top=="bra": o.append(worm("top_bra",[pt(mid(hip,nk,.62),chest*.97,.064),pt(mid(hip,nk,.76),chest*1.02,.068)]))
    if top=="suit": c=mid(hip,nk,.8); o+=[prism("shirt_v",[(c[0]-.02*H,c[1]+.045*H),(c[0]+.02*H,c[1]+.045*H),(c[0],c[1]-.075*H)],c[2]-.071*H*w,c[2]-.066*H*w),prism("tie_front",[(c[0]-.006*H,c[1]+.04*H),(c[0]+.006*H,c[1]+.04*H),(c[0]+.008*H,c[1]-.05*H),(c[0],c[1]-.066*H),(c[0]-.008*H,c[1]-.05*H)],c[2]-.074*H*w,c[2]-.071*H*w)]
    for i,s in enumerate((-1,1)):                                         # arms
        e,x=h(p["arms"][i][0]),h(p["arms"][i][1]); e[0]*=w**.6; short=top in("short","apron"); a=sh[i]
        o.append(worm(f"{arm}_a{i}",[pt(a,.032),pt(mid(a,e,.5),.030),pt(e,.025)]+([pt(mid(e,x,.5),.023),pt(x,.019)] if top in("long","suit") or arm=="skin" else []))); 
        if short: o.append(worm(f"skin_f{i}",[pt(e,.021),pt(mid(e,x,.4),.021),pt(x,.014)]))
        d=(x-e)/np.linalg.norm(x-e); o.append(worm(f"skin_h{i}",[pt(x,.015,.013),pt(x+d*.028*H,.022,.014),pt(x+d*.055*H,.010,.009)]))
    hs=H*head; c=nk+np.array([0,.060*hs,-.008*H]); fz=lambda x,y:(c[0]+x*hs,c[1]+y*hs,c[2]-np.sqrt(max(0,1-(x/.043)**2-(y/.066)**2))*.052*hs); o.append(worm("skin_neck",[pt(nk-[0,.02*H,0],.030),(*(nk+[0,.03*H,-.004*H]),.026*H,.026*H)]))
    o.append(worm("skin_head",[(c[0],c[1]-.062*hs,c[2]-.008*hs,.016*hs,.02*hs),(c[0],c[1]-.045*hs,c[2]-.006*hs,.031*hs,.036*hs),(c[0],c[1]-.01*hs,c[2],.041*hs,.049*hs),(c[0],c[1]+.03*hs,c[2],.042*hs,.05*hs),(c[0],c[1]+.058*hs,c[2],.026*hs,.032*hs),(c[0],c[1]+.066*hs,c[2],.006*hs,.008*hs)]))
    if face:
        for s in (-1,1): o+=[ball(f"white_e{s}",fz(s*.017,.006),(.0075*hs,.0045*hs,.003*hs)),ball(f"ink_e{s}",np.array(fz(s*.017,.006))-[0,0,.003*hs],(.0036*hs,.0042*hs,.002*hs)),ball(f"hair_b{s}",fz(s*.017,.019),(.0095*hs,.0022*hs,.003*hs)),ball(f"skin_ear{s}",(c[0]+s*.042*hs,c[1],c[2]+.004*hs),(.006*hs,.013*hs,.008*hs))]
        o+=[worm("skin_nose",[(*fz(0,.006),.003*hs),(*(np.array(fz(0,-.012))-[0,0,.006*hs]),.0062*hs)]),ball("lips",fz(0,-.031),(.0125*hs,.0032*hs,.003*hs))]
    if not bald:
        o.append(worm("hair_cap",[(c[0],c[1]+.036*hs,c[2]+.014*hs,.046*hs,.046*hs),(c[0],c[1]+.048*hs,c[2]+.006*hs,.045*hs,.051*hs),(c[0],c[1]+.064*hs,c[2]+.003*hs,.032*hs,.038*hs),(c[0],c[1]+.074*hs,c[2]+.003*hs,.010*hs,.012*hs)]))
        o.append(worm("hair_back",[(c[0],c[1]-.03*hs,c[2]+.022*hs,.036*hs,.030*hs),(c[0],c[1]+.01*hs,c[2]+.018*hs,.0475*hs,.036*hs),(c[0],c[1]+.045*hs,c[2]+.014*hs,.0465*hs,.042*hs)]))
        if not hat: o.append(worm("hair_fringe",[(c[0]-.036*hs,c[1]+.030*hs,c[2]-.030*hs,.010*hs),(c[0],c[1]+.046*hs,c[2]-.043*hs,.011*hs),(c[0]+.036*hs,c[1]+.030*hs,c[2]-.030*hs,.010*hs)],ref=(0,0,1)))
        if hair=="long": o.append(worm("hair_long",[(c[0],c[1]+.04*hs,c[2]+.022*hs,.047*hs,.032*hs),(c[0],c[1]-.03*hs,c[2]+.03*hs,.054*hs,.026*hs),(c[0],c[1]-.10*hs,c[2]+.036*hs,.052*hs,.02*hs),(c[0],c[1]-.135*hs,c[2]+.04*hs,.03*hs,.014*hs)]))
    t=c[1]+.045*hs
    if hat=="cap": o+=[worm("hat_crown",[(c[0],t-.012*hs,c[2]+.002*hs,.049*hs,.055*hs),(c[0],t+.016*hs,c[2],.044*hs,.05*hs),(c[0],t+.032*hs,c[2],.014*hs,.016*hs)]),worm("hat_brim",[(c[0],t-.010*hs,c[2]-.03*hs,.006*hs,.044*hs),(c[0],t-.014*hs,c[2]-.095*hs,.004*hs,.034*hs)],ref=(1,0,0))]
    if hat in("brim","cowboy"): r=.10 if hat=="brim" else .115; o+=[worm("hat_brim",[(c[0],t-.008*hs,c[2],r*hs,r*.9*hs),(c[0],t,c[2],r*hs,r*.9*hs)],end="^"),worm("hat_crown",[(c[0],t-.002*hs,c[2],.05*hs,.056*hs),(c[0],t+.04*hs,c[2],.045*hs,.05*hs),(c[0],t+.055*hs,c[2],.03*hs,.03*hs)])]
    if hat=="helmet": o.append(worm("hat_shell",[(c[0],c[1]+.012*hs,c[2]+.010*hs,.056*hs,.060*hs),(c[0],t,c[2]+.004*hs,.054*hs,.062*hs),(c[0],t+.030*hs,c[2],.036*hs,.042*hs),(c[0],t+.040*hs,c[2],.010*hs,.01*hs)]))
    if hat=="chef": o+=[worm("hat_band",[(c[0],t-.01*hs,c[2],.05*hs,.055*hs),(c[0],t+.03*hs,c[2],.05*hs,.055*hs)]),worm("hat_puff",[(c[0],t+.03*hs,c[2],.05*hs,.05*hs),(c[0],t+.07*hs,c[2],.07*hs,.07*hs),(c[0],t+.10*hs,c[2],.05*hs,.05*hs)])]
    L,Rr=(h(p["arms"][i][1])+(h(p["arms"][i][1])-h(p["arms"][i][0]))*.16 for i in (0,1))
    for it in gear:
        if it=="racket": a=Rr; d=np.array([.35,.86,-.2]); d/=np.linalg.norm(d); o+=[rod("gear_grip",a-d*8,a+d*26,1.5),*[(x[0],*(q for q in x[1:])) for x in tube("gear_ring",loop(tuple(a+d*44),12,16,-22,k=18),1.0)],worm("net_face",[(*(a+d*30),8,.3),(*(a+d*44),11,.3),(*(a+d*58),8,.3)])]
        if it=="bat": a=Rr; d=np.array([.25,.93,.28]); o.append(worm("wood_bat",[(*(a-d*14),1.5),(*(a+d*20),1.6),(*(a+d*46),3.1),(*(a+d*70),3.3)]))
        if it=="glove": o.append(cap("leather_glove",L,(9,11,6)))
        if it=="ball": o.append(ball("white_ball",Rr,(3.7,3.7,3.7)))
        if it=="poles": o+=[rod(f"gear_pole{i}",a+[0,6,0],(a[0]+s*10,1,a[2]+32),.9,end="~") for i,(a,s) in enumerate(((L,-1),(Rr,1)))]
        if it=="skis": o+=[worm(f"blade_{s}",[(s*.055*H,1.2,70,.9,4.5),(s*.055*H,1.2,-70,.9,4.5),(s*.055*H,7,-92,.7,3.5)],ref=(1,0,0)) for s in (-1,1)]
        if it in("snowboard","skateboard"): q=12 if it=="skateboard" else 2; X=40 if q>2 else 72; o.append(worm("blade_deck",[(-X-8,q+5,0,1,7),(-X,q,0,1.1,11),(X,q,0,1.1,11),(X+8,q+5,0,1,7)],ref=(0,0,1)))
        if it=="skateboard": o+=[disc(f"white_w{i}",x,3.5,z-2,z+2,3.5,k=12) for i,(x,z) in enumerate(((-26,-7),(26,-7),(-26,7),(26,7)))]
        if it=="surfboard": o.append(worm("blade_deck",[(-118,7,0,1,3),(-90,2.5,0,2.5,20),(0,1.5,0,3,26),(85,2.5,0,2.5,20),(108,3,0,1.5,7)],ref=(0,0,1)))
        if it=="mask": o.append(worm("hat_mask",[(c[0],c[1]-.05*hs,c[2]-.05*hs,.036*hs,.012*hs),(c[0],c[1]+.03*hs,c[2]-.055*hs,.046*hs,.012*hs)]))
        if it=="apron": a=mid(hip,nk,.6); o.append(worm("white_apron",[(a[0],a[1],a[2]-.06*H,.06*H,.012*H),(hip[0],hip[1],hip[2]-.06*H,.086*H,.014*H),(hip[0],hip[1]-.2*H,hip[2]-.055*H,.09*H,.012*H)]))
        if it=="badge": a=mid(hip,nk,.74); o+=[ball("gold_badge",(a[0]+.045*H,a[1],a[2]-.066*H),(3,3.6,1)),worm("ink_belt",[pt(hip+up*.035*H,.087,.063),pt(hip+up*.06*H,.085,.062)])]
    if gear and any(g in("skateboard","surfboard","snowboard") for g in gear):
        q=14 if "skateboard" in gear else 4; o=[(x[0],*([r+[0,q,0] for r in x[1:]] if not x[0].startswith(("blade","white_w")) else x[1:])) for x in o]
    return o
SKIN=dict(a=([226,178,146],.25),b=([168,116,82],.25),c=([112,74,52],.25))
def P(**k): return k
def look(top="blue",bottom="navy",hair="brown_hair",skin="skin_a",shoes="black",hat="red",**k): return dict(top=top,bottom=bottom,hair=hair,skin=skin,shoes=shoes,hat=hat,white="white",ink="black",lips="lip",shirt="white",tie="red",gear="black",net="white",wood="oak",leather="leather",blade="yellow",gold="gold",**k)
PEOPLE={
 "man":(P(),look()),"person":(P(pose="walk"),look("green","gray")),"woman":(P(H=165,female=True,hair="long"),look("red","navy","dark_hair")),"boy":(P(H=128,head=1.24,top="short",bottom="shorts"),look("red","blue")),"girl":(P(H=124,head=1.26,female=True,top="short",bottom="dress",hair="long"),look("pink","pink","blond_hair")),"child":(P(H=112,head=1.33,top="short"),look("yellow","blue")),"kid":(P(H=118,head=1.3,top="short",bottom="shorts",pose="walk"),look("orange","navy","dark_hair","skin_b")),"baby":(P(H=72,head=1.75,wide=1.25,pose="floor",top="short",bottom="shorts",hair="short"),look("pale_blue","white","blond_hair",shoes="white")),
 "guy":(P(top="short"),look("gray","blue","dark_hair","skin_b")),"male":(P(top="short"),look("white","navy","dark_hair")),"lady":(P(H=165,female=True,hair="long",bottom="skirt"),look("white","red","brown_hair")),"female":(P(H=166,female=True,hair="long"),look("green","black","brown_hair","skin_b")),"young_man":(P(H=178,top="short",pose="walk"),look("blue","gray","brown_hair")),"young_girl":(P(H=130,head=1.22,female=True,top="short",bottom="skirt",hair="long"),look("white","pink","brown_hair")),"young_woman":(P(H=167,female=True,hair="long",top="short"),look("yellow","blue","blond_hair")),"young_lady":(P(H=167,female=True,hair="long",bottom="dress",top="strap"),look("teal","teal","dark_hair","skin_b")),"adult":(P(),look("brown","black")),"someone":(P(pose="walk"),look("gray","black","dark_hair","skin_b")),"mother":(P(H=166,female=True,hair="long",bottom="dress",top="short"),look("blue","blue")),"pedestrian":(P(pose="walk"),look("black","gray","dark_hair")),"toddler":(P(H=84,head=1.6,wide=1.15,top="short",bottom="shorts"),look("red","blue","blond_hair")),"doll":(P(H=40,head=1.9,wide=1.1,female=True,hair="long",bottom="dress",top="short"),look("pink","pink","blond_hair")),"statue":(P(H=210,pose="reach",face=False),{k:"stone" for k in look()}),
 "surfer":(P(pose="surf",top="long",gear=("surfboard",)),look("black","black",blade_="") ),"skier":(P(pose="ski",hat="helmet",gear=("poles","skis")),look("red","black",hat="black",blade_="")),"snowboarder":(P(pose="surf",hat="helmet",gear=("snowboard",)),look("green","gray",hat="black",blade_="")),"skateboarder":(P(pose="surf",top="short",hat="cap",gear=("skateboard",)),look("black","blue",blade_="")),"boarder":(P(pose="surf",hat="helmet",gear=("snowboard",)),look("orange","black",blade_="")),
 "tennis_player":(P(pose="swing",top="short",bottom="shorts",hat="cap",gear=("racket",)),look("white","white",shoes="white",hat="white")),"baseball_player":(P(pose="bat",top="short",hat="helmet",gear=("bat",)),look("white","white",hat="red")),"batter":(P(pose="bat",top="short",hat="helmet",gear=("bat",)),look("gray","gray",hat="blue")),"pitcher":(P(pose="throw",hat="cap",gear=("glove","ball")),look("white","white",hat="navy")),"catcher":(P(pose="crouch",hat="helmet",gear=("glove","mask")),look("blue","gray",hat="navy")),"umpire":(P(pose="crouch",hat="cap",gear=("mask",)),look("black","gray",hat="black")),"soccer_player":(P(pose="walk",top="short",bottom="shorts"),look("red","white","dark_hair",shoes="white")),"player":(P(pose="walk",top="short",bottom="shorts"),look("yellow","blue","dark_hair","skin_c",shoes="white")),"coach":(P(hat="cap"),look("red","black",hat="red")),
 "police_officer":(P(hat="cap",gear=("badge",)),look("navy","navy",hat="navy")),"policeman":(P(hat="cap",gear=("badge",)),look("navy","navy",hat="navy")),"chef":(P(hat="chef",gear=("apron",)),look("white","black",hat="white")),"cook":(P(hat="chef",gear=("apron",),top="short"),look("white","gray",hat="white")),"rider":(P(pose="ride",hat="helmet"),look("red","cream",hat="black")),"jockey":(P(H=160,pose="ride",hat="helmet"),look("yellow","white",hat="red")),"passenger":(P(pose="sit"),look("teal","gray")),"cowboy":(P(hat="cowboy"),look("brown","blue",hat="leather")),"bride":(P(H=166,female=True,hair="long",bottom="dress",top="strap"),look("white","white")),"businessman":(P(top="suit"),look("charcoal","charcoal")),"farmer":(P(hat="brim"),look("red","blue",hat="straw")),
}
# ---------------------------------------------------------------- animals
def fourleg(SH,L,rb,rl,neck,nr,head,hr,leg,ears,tail,snout=.5,droop=20,coat="",horns=None,mane=False,foot="hoof",pose="stand",extra=()):
    """SH shoulder height, L trunk length, rb/rl trunk radii, neck (length, degrees up), head length, leg radius."""
    o=[]; y=SH-rb; phi=0.
    if pose=="lie": y=rb*.98
    if pose=="sit": phi=np.radians(40); y=rb*.95; neck=(neck[0],neck[1]-22); droop=droop+34
    if pose=="graze": neck=(max(neck[0],SH*.50),-48); droop=62
    a=np.radians(neck[1]); nb=np.array([-L*.47,y+rb*.30,0]); ne=nb+neck[0]*np.array([-np.cos(a),np.sin(a),0]); body=[(L*.54,y+.22*rb,0,rb*.40,rl*.4),(L*.44,y+.10*rb,0,rb*.86,rl*.9),(L*.16,y-.02*rb,0,rb*.98,rl),(-L*.18,y-.04*rb,0,rb*1.02,rl),(-L*.40,y+.05*rb,0,rb*.95,rl*.86),(*(nb+(ne-nb)*.30),nr[0],nr[0]*.8),(*(nb+(ne-nb)*.72),(nr[0]+nr[1])/2,(nr[0]+nr[1])*.38),(*ne,nr[1],nr[1]*.85)]; o.append(worm("coat_body",body,k=16))
    d=np.radians(droop); D=np.array([-np.cos(d),-np.sin(d),0]); U=np.array([-np.sin(d),np.cos(d),0]); q=lambda t,u=0,z=0:ne+D*head*t+U*hr*u+np.array([0,0,z*hr]); o.append(worm("coat_head",[(*q(-.14,.05),hr*.72,hr*.66),(*q(.14,.06),hr,hr*.88),(*q(.42,-.04),hr*(.5+snout*.52),hr*(.45+snout*.45)),(*q(.78,-.12),hr*(.28+snout*.52),hr*(.28+snout*.45)),(*q(1,-.14),hr*(.14+snout*.42),hr*(.16+snout*.36))]))
    o.append(ball("nose",q(1.02,.10),(hr*.14,hr*.15,hr*.24))); 
    for s in (-1,1):
        o+=[ball(f"ink_eye{s}",q(.26,.36,s*.74),(hr*.13,hr*.14,hr*.10)),ball(f"white_eye{s}",q(.25,.41,s*.83),(hr*.04,hr*.04,hr*.04))]
        kind,sz=ears; b=q(-.04,.70,s*.55); e=sz*hr
        if kind=="point": o.append(worm(f"coat_ear{s}",[(*b,e*.34,e*.20),(*(b+U*e*.55+np.array([0,0,s*e*.16])),e*.27,e*.12),(*(b+U*e*1.1+np.array([0,0,s*e*.24])),e*.04,e*.03)],ref=(1,0,0)))
        if kind=="flop": o.append(worm(f"dark_ear{s}",[(*q(-.02,.62,s*.72),e*.22,e*.10),(*(q(0,.25,s*1.02)-[0,e*.35,0]),e*.34,e*.10),(*(q(0,0,s*1.02)-[0,e*.9,0]),e*.16,e*.06)],ref=(1,0,0)))
        if kind=="round": o+=[ball(f"coat_ear{s}",b+U*e*.3,(e*.42,e*.46,e*.18))]
        if kind=="side": o.append(worm(f"coat_ear{s}",[(*q(-.02,.45,s*.7),e*.14),(*(q(.02,.40,s*.8)+[0,0,s*e*.6]),e*.25,e*.10),(*(q(.04,.2,s*.8)+[0,0,s*e*1.15]),e*.05)]))
        if kind=="fan": c=ne+np.array([hr*.35,hr*.05,s*hr*.95]); o.append(worm(f"coat_ear{s}",[(*(c+U*e*.55),e*.35,e*.05),(*(c+[e*.28,0,s*e*.16]),e*.56,e*.07),(*(c-U*e*.7+[e*.18,0,s*e*.1]),e*.24,e*.05)],ref=(0,0,1)))
        if horns: o.append(worm(f"horn_{s}",[(*(q(-.02,.72,s*.42)),hr*.14),(*(q(-.10,.72+horns*.6,s*(.5+horns*.45))),hr*.10),(*(q(.0,.8+horns*1.3,s*(.5+horns*.55))),hr*.03)]))
    step=.055*L; hx=L*.34; spin=lambda p:np.array([hx+(p[0]-hx)*np.cos(phi)+(p[1]-y)*np.sin(phi),y-(p[0]-hx)*np.sin(phi)+(p[1]-y)*np.cos(phi)])
    for i,(x,z,s) in enumerate(((-L*.36,-1,-1),(-L*.36,1,1),(L*.40,-1,1),(L*.40,1,-1))):
        z*=rl*.58; f=i<2; r=leg; X=x+s*step
        if pose=="lie" or (pose=="sit" and not f):                        # folded legs, feet forward
            w=np.sign(z); reach=max(SH*.42,r*6); z2=w*(rl*.72 if f else rl*.98)
            if f: P_=[(x,y*.95,z,r*1.9,r*1.5),(x+.04*L,r*1.9,z2,r*1.35,r*1.2),(x-reach*.45,r*1.15,z2,r,r),(x-reach,r*.95,z2,r*.85,r*.85)]
            else: P_=[(x-.02*L,y+rb*.05,z,rb*.70,r*1.9),(x-.10*L,y*.62,z2,rb*.52,r*1.8),(x-.02*L,r*1.3,z2,r*1.3,r*1.2),(x-.02*L-reach*.6,r*1.0,z2,r*.95,r*.95)]
        elif pose=="sit": u,v=spin((x,y-rb*.1)); P_=[(u,v,z,r*1.9,r*1.5),(u-.02*L,v*.66,z,r*1.3,r*1.15),(u-.03*L,v*.30,z,r*.9,r*.86),(u-.03*L,SH*.045,z,r*.78,r*.78)]
        elif f: P_=[(x,y+rb*.05,z,r*1.9,r*1.5),(x+.01*L,y-rb*.75,z,r*1.35,r*1.15),(x+(X-x)*.5-.015*L,SH*.30,z,r*.92,r*.86),((X+x)/2+(X-x)*.35,SH*.14,z,r*.66,r*.66),(X,SH*.045,z,r*.74,r*.74)]
        else: P_=[(x-.02*L,y+rb*.10,z,rb*.72,r*1.7),(x+.0*L,y-rb*.62,z,rb*.46,r*1.4),(x+.075*L+(X-x)*.4,SH*.30,z,r*.95,r*.85),(x+.05*L+(X-x)*.8,SH*.14,z,r*.66,r*.64),(X+.035*L,SH*.045,z,r*.74,r*.74)]
        z=P_[-1][2]
        o.append(worm(f"coat_leg{i}",P_)); fx=P_[-1][0]
        o.append(worm(f"hoof_{i}",[(fx,SH*.06,z,r*.78,r*.8),(fx-r*.2,0,z,r*1.05,r*1.0)]) if foot=="hoof" and pose not in("lie",) else worm(f"coat_paw{i}",[(fx+r*.5,r*.55,z,r*.6,r*.95),(fx-r*.7,r*.6,z,r*.66,r*1.05),(fx-r*1.9,r*.42,z,r*.42,r*.85)],ref=(0,0,1)))
    tl,tr,ta,kind=tail; b=np.array([L*.53,y+rb*.5,0]); t=np.radians(ta); e=b+tl*np.array([np.cos(t),np.sin(t),0])
    if kind=="thin": o.append(worm("coat_tail",[(*b,tr*1.3),(*((b+e)/2+[tl*.12,0,0]),tr),(*e,tr*.7)])); 
    if kind=="tuft": o+=[worm("coat_tail",[(*b,tr*1.2),(*((b+e)/2+[tl*.10,0,0]),tr),(*e,tr*.7)]),worm("dark_tuft",[(*e,tr*.8),(*(e+(e-b)*.14),tr*2.2),(*(e+(e-b)*.30),tr*.4)])]
    if kind=="hair": o.append(worm("dark_tail",[(*b,tr),(*((b+e)/2+[tl*.16,0,0]),tr*1.9),(*e,tr*.6)]))
    if kind=="puff": o.append(ball("coat_tail",b+[tr*.6,0,0],(tr,tr,tr)))
    if mane: n=ne-nb; u=np.array([n[1],-n[0],0])/max(np.linalg.norm(n),1e-6); o.append(worm("dark_mane",[(*(ne+u*nr[1]*.9+[0,hr*.4,0]),nr[1]*.42,nr[1]*.22),(*(nb+n*.55+u*(nr[0]+nr[1])*.47),nr[1]*.5,nr[1]*.24),(*(nb+n*.05+u*nr[0]*.95),nr[1]*.4,nr[1]*.2)]))
    if coat in("stripes","tabby"):
        B=smooth([p if len(p)==5 else (*p,p[3]) for p in body],9); N=len(B)
        for j in range(5,N-4,5 if coat=="stripes" else 7): w=B[j:j+(3 if coat=="stripes" else 2)].copy(); w[:,3:]*=1.012; o.append(worm(f"dark_s{j}",w,fine=1,end="$"))
        for i in range(4):
            g=next(p for p in o if p[0].startswith(f"coat_leg{i}"))[1:]
            for j in range(7,len(g)-1,3): R=[r.mean(0)+(r-r.mean(0))*1.05 for r in g[j:j+2]]; o.append((f"dark_l{i}{j}$",R[0],R[0]*.45+R[1]*.55))
    if coat in("patches","spots"):
        rng=np.random.default_rng(4); B=smooth([p if len(p)==5 else (*p,p[3]) for p in body],6); M=(3,15) if coat=="patches" else (26,1)
        for s in (-1,1):
            for j in range(3,len(B)-2,7 if coat=="patches" else 2):
                for lift in ((.15,) if coat=="patches" else (-.55,0,.55)):
                    c=B[j]; v=lift+rng.uniform(-.16,.16); k=rng.uniform(.30,.55) if coat=="patches" else .20; z=s*c[4]*np.sqrt(max(.05,1-v*v)); o.append(ball(f"dark_p{s}{j}{lift}",(c[0],c[1]+v*c[3],z*.97),(c[3]*k*1.2,c[3]*k,c[4]*.12+.3),rng.uniform(-40,40)))
    o+=[e(ne,hr,y,L,rb,rl) for e in extra]
    if phi: o=[(n,*R) if "_leg" in n or "hoof" in n or "paw" in n or n.startswith("dark_l") else (n,*(np.c_[hx+(r[:,0]-hx)*np.cos(phi)+(r[:,1]-y)*np.sin(phi),y-(r[:,0]-hx)*np.sin(phi)+(r[:,1]-y)*np.cos(phi),r[:,2]] for r in R)) for n,*R in o]
    if pose in("sit","lie"): o=[(n,*(np.c_[r[:,0],np.maximum(r[:,1],.02*(r[:,0]-r[:,0].min())),r[:,2]] for r in R)) for n,*R in o]
    return o
def trunk(ne,hr,y,L,rb,rl): return worm("coat_trunk",[(ne[0]-hr*.95,ne[1]-hr*.25,0,hr*.46),(ne[0]-hr*1.55,ne[1]-hr*1.3,0,hr*.34),(ne[0]-hr*1.6,ne[1]-hr*2.6,0,hr*.25),(ne[0]-hr*2.0,ne[1]-hr*3.4,0,hr*.17)])
def tusk(s): return lambda ne,hr,y,L,rb,rl:worm(f"horn_t{s}",[(ne[0]-hr*.9,ne[1]-hr*.75,s*hr*.45,hr*.12),(ne[0]-hr*1.5,ne[1]-hr*1.15,s*hr*.55,hr*.10),(ne[0]-hr*2.0,ne[1]-hr*1.0,s*hr*.5,hr*.03)])
def wool(j,x,v,k): return lambda ne,hr,y,L,rb,rl:ball(f"coat_w{j}",(x*L,y+v*rb,-rl*.80),(rb*k,rb*k*.9,rl*.62))
def ruff(ne,hr,y,L,rb,rl): return worm('dark_ruff',[(ne[0]+hr*1.5,ne[1]-hr*.5,0,hr*1.35,hr*1.15),(ne[0]+hr*.6,ne[1]-hr*.1,0,hr*1.75,hr*1.45),(ne[0]-hr*.05,ne[1]+hr*.1,0,hr*1.5,hr*1.25),(ne[0]-hr*.2,ne[1]+hr*.1,0,hr*1.1,hr*.95)])
def M(coat,dark="black",hoof="black",horn="cream"): return dict(coat=coat,dark=dark,hoof=hoof,horn=horn,nose="black",ink="black",white="white")
DOG=dict(SH=58,L=62,rb=14,rl=11,neck=(20,52),nr=(9.5,7.5),head=21,hr=8.6,leg=3.7,ears=("flop",1.5),tail=(30,2.2,42,"thin"),snout=.62,droop=12,foot="paw"); CAT=dict(SH=27,L=35,rb=7.4,rl=6,neck=(7.5,42),nr=(5.6,5),head=8.2,hr=5.7,leg=2.0,ears=("point",.95),tail=(27,1.5,58,"thin"),snout=.34,droop=10,foot="paw",coat="tabby"); COW=dict(SH=140,L=150,rb=37,rl=29,neck=(42,22),nr=(24,16),head=48,hr=15.5,leg=8.2,ears=("side",1.35),tail=(82,2.6,-80,"tuft"),snout=.78,droop=32,horns=.55); HORSE=dict(SH=155,L=140,rb=33,rl=25,neck=(68,50),nr=(23,12),head=56,hr=14,leg=7.2,ears=("point",.9),tail=(88,7,-74,"hair"),snout=.62,droop=40,mane=True); SHEEP=dict(SH=74,L=78,rb=24,rl=21,neck=(15,34),nr=(14,9.5),head=23,hr=7.8,leg=3.5,ears=("side",1.5),tail=(6,6,0,"puff"),snout=.66,droop=30)
ANIMAL={
 "dog":(DOG,M("tan","brown")),"cat":(CAT,M("orange_fur","rust")),"kitten":(CAT|dict(SH=15,L=18,rb=4.4,rl=3.7,neck=(4,40),nr=(3.6,3.3),head=6.2,hr=4.4,leg=1.4,tail=(12,1.1,60,"thin")),M("gray_fur","charcoal")),"puppy":(DOG|dict(SH=28,L=30,rb=8.5,rl=7,neck=(8,48),nr=(6.5,5.6),head=12.5,hr=6.4,leg=2.6,tail=(13,1.5,45,"thin")),M("cream","brown")),"horse":(HORSE,M("chestnut","black")),"cow":(COW|dict(coat="patches"),M("white","black",hoof="charcoal")),"sheep":(SHEEP|dict(extra=[wool(j,x,v,k) for j,(x,v,k) in enumerate(((-.38,.2,.50),(-.2,.45,.46),(0,.5,.48),(.2,.45,.47),(.4,.25,.48),(-.3,-.25,.46),(-.08,-.1,.5),(.14,-.15,.5),(.34,-.25,.46)))]),M("cream","black")),"lamb":(SHEEP|dict(SH=44,L=40,rb=12,rl=10,neck=(11,46),nr=(7,5.6),head=14,hr=5.4,leg=2.5,tail=(5,3.5,0,"puff")),M("cream","black")),"goat":(SHEEP|dict(SH=70,L=70,rb=17,rl=13,neck=(24,48),nr=(10,7),horns=.9,tail=(12,2.4,35,"thin")),M("tan","brown")),
 "elephant":(dict(SH=290,L=270,rb=92,rl=74,neck=(52,20),nr=(64,54),head=66,hr=50,leg=27,ears=("fan",1.7),tail=(120,5,-78,"tuft"),snout=.55,droop=48,extra=(trunk,tusk(-1),tusk(1))),M("elephant","charcoal","stone","cream")),"zebra":(HORSE|dict(SH=132,L=122,rb=30,rl=23,neck=(52,46),nr=(21,12),coat="stripes",tail=(60,3,-76,"tuft")),M("white","black")),"giraffe":(dict(SH=300,L=170,rb=48,rl=36,neck=(215,66),nr=(40,16),head=66,hr=18,leg=12,ears=("side",1.3),tail=(110,3.5,-80,"tuft"),snout=.6,droop=28,horns=.35,coat="spots"),M("giraffe","patch","charcoal","patch")),"bear":(dict(SH=98,L=128,rb=36,rl=31,neck=(26,16),nr=(27,20),head=38,hr=18,leg=11,ears=("round",.75),tail=(6,6,0,"puff"),snout=.52,droop=18,foot="paw"),M("bear")),"polar_bear":(dict(SH=116,L=150,rb=40,rl=34,neck=(42,14),nr=(28,19),head=42,hr=18,leg=13,ears=("round",.6),tail=(7,7,0,"puff"),snout=.52,droop=16,foot="paw"),M("cream")),
 "bull":(COW|dict(SH=148,rb=42,horns=1.0),M("chestnut","black")),"calf":(COW|dict(SH=86,L=78,rb=18,rl=14,neck=(24,34),nr=(12,9),head=28,hr=9.5,leg=5,horns=None,tail=(42,1.7,-80,"tuft"),coat="patches"),M("white","brown")),"deer":(HORSE|dict(SH=100,L=92,rb=20,rl=15,neck=(48,58),nr=(13,7.5),head=30,hr=8.5,leg=4,ears=("side",1.6),mane=False,tail=(12,3,-30,"thin"),horns=1.9),M("tan","brown",horn="brown")),"pony":(HORSE|dict(SH=112,L=108,rb=28,rl=22,neck=(46,50),nr=(19,11),head=42,hr=12),M("cream","brown")),"lion":(dict(SH=102,L=132,rb=27,rl=20,neck=(24,30),nr=(28,22),head=34,hr=16,leg=8,ears=("round",.6),tail=(85,2.6,-35,"tuft"),snout=.6,droop=14,foot="paw",extra=(ruff,)),M("giraffe","patch")),"pig":(dict(SH=70,L=92,rb=26,rl=22,neck=(12,8),nr=(20,16),head=30,hr=14,leg=5.5,ears=("point",.8),tail=(12,1.4,40,"thin"),snout=.72,droop=22),M("pink_skin")),"rabbit":(dict(SH=17,L=22,rb=7,rl=6,neck=(4,38),nr=(5,4.4),head=8,hr=4.4,leg=1.8,ears=("point",2.3),tail=(3,3,0,"puff"),snout=.5,droop=16,foot="paw"),M("gray_fur")),
}
def bird(L=18,r=5,neck=(4,55),nr=3,hr=3.1,beak=3,leg=6,tail=8,wing=1.,web=False,fly=False,fan=False,comb=False):
    y=leg+r*.95; a=np.radians(neck[1]); nb=np.array([-L*.36,y+r*.35,0]); ne=nb+neck[0]*np.array([-np.cos(a),np.sin(a),0]); o=[worm("coat_body",[(L*.56,y+r*.25,0,r*.28,r*.4),(L*.25,y+.02*r,0,r*.85,r*.82),(-L*.10,y,0,r,r*.95),(-L*.34,y+.22*r,0,r*.78,r*.72),(*(nb+(ne-nb)*.5),(nr+r*.4)/1.5,nr*.9),(*ne,nr,nr)]),cap("head",ne+[-hr*.25,hr*.25,0],(hr*1.08,hr,hr*.92))]
    o+=[worm("beak",[(ne[0]-hr*1.0,ne[1]+hr*.15,0,hr*.34,hr*.30),(ne[0]-hr*1.1-beak,ne[1]-hr*.05,0,hr*.10,hr*(.25 if web else .08))]),worm("dark_tail",[(L*.45,y+r*.3,0,r*.25,r*.45),(L*.5+tail,y+r*.35,0,r*.10,r*.5)])]
    for s in (-1,1):
        o+=[ball(f"ink_eye{s}",ne+[-hr*.5,hr*.45,s*hr*.80],(hr*.17,hr*.17,hr*.12))]
        o.append(worm(f"wing_{s}",[(-L*.10,y+r*.4,s*r*.7,r*.95,r*.25),(-L*.05,y+r*2.6,s*r*2.6,r*.95,r*.12),(L*.12,y+r*4.6,s*r*4.6,r*.62,r*.08),(L*.36,y+r*5.6,s*r*6.0,r*.10,r*.05)],ref=(0,1,0)) if fly else worm(f"wing_{s}",[(-L*.24,y+r*.22,s*r*.86,r*.34,r*.16),(L*.04,y+r*.14,s*r*.98,r*.58,r*.16),(L*.30,y+r*.12,s*r*.72,r*.36,r*.12),(L*.52,y+r*.2,s*r*.35,r*.10,r*.06)]))
        if not fly: o+=[rod(f"beak_leg{s}",(L*.04,y-r*.75,s*r*.42),(L*.04,.5,s*r*.42),max(.22,leg*.045)),worm(f"beak_foot{s}",[(L*.08,.35,s*r*.42,.3,.35*r if web else .2*r),(-L*.08-.5,.3,s*r*.42,.25,.45*r if web else .25*r)],ref=(0,0,1))]
    if fan: o+=[prism(f"dark_f{i}",[(L*.42,y),(L*.42+np.cos(t)*r*2.6,y+np.sin(t)*r*2.9),(L*.42+np.cos(t+.2)*r*2.6,y+np.sin(t+.2)*r*2.9)],-.5,.5) for i,t in enumerate(np.linspace(.2,2.0,9))]
    if comb: o+=[ball("comb",ne+[-hr*.1,hr*1.35,0],(hr*.7,hr*.45,hr*.14)),ball("comb_w",ne+[-hr*1.0,-hr*.8,0],(hr*.25,hr*.5,hr*.14))]
    return o
def B(coat,wing=None,beak="orange",head=None,dark="charcoal"): return dict(coat=coat,wing=wing or coat,beak=beak,head=head or coat,dark=dark,ink="black",comb="red")
BIRD={"bird":({},B("tan","brown",head="brown")),"duck":(dict(L=38,r=10,neck=(11,70),nr=4.2,hr=5,beak=6,leg=5,tail=7,web=True),B("gray_fur","brown",head="green")),"seagull":(dict(L=34,r=7.5,neck=(6,55),nr=4,hr=4.2,beak=5,leg=10,tail=12,web=True),B("white","gray",beak="yellow",dark="black")),"swan":(dict(L=78,r=20,neck=(58,72),nr=5.5,hr=6.5,beak=10,leg=8,tail=14,web=True),B("white",beak="orange",dark="white")),"goose":(dict(L=58,r=15,neck=(36,70),nr=5,hr=5.6,beak=7,leg=14,tail=10,web=True),B("gray_fur","brown",head="black",dark="black")),"chicken":(dict(L=34,r=11,neck=(11,60),nr=5,hr=4.4,beak=3.2,leg=11,tail=12,comb=True),B("white",beak="yellow",dark="cream")),"turkey_bird":(dict(L=56,r=17,neck=(20,66),nr=5,hr=5,beak=4,leg=18,tail=4,fan=True,comb=True),B("brown","bear")),"pigeon":(dict(L=25,r=6.6,neck=(5,56),nr=3.7,hr=3.4,beak=2.4,leg=6,tail=9),B("gray_fur","gray",beak="pink_skin",head="teal")),"flying_bird":(dict(L=30,r=5,fly=True),B("white","gray"))}

def head_only():
    """The head of a standing person, on its own."""
    return [(n,*(r-[0,140.,0] for r in R)) for n,*R in person() if n.startswith(("skin_head","skin_neck","skin_ear","skin_nose","white_e","ink_e","hair","lips"))]
def mounted():
    """A person astride a horse."""
    k=ANIMAL["horse"][0]; t=np.radians(-90.); M_=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]]); return fourleg(**k)+[(n,*(r@M_+[-k["L"]*.02,k["SH"]-6,0] for r in R)) for n,*R in person(pose="ride",face=False)]
