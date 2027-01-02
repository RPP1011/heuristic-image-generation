"""Ten nouns from shared solids. Front faces the viewer (-z), or left (-x) for things seen from the side. Units: cm."""
import numpy as np
def prism(n,p,z0,z1): p=np.array(p,float); return (n,*(np.c_[p,np.full(len(p),z)] for z in (z0,z1)))      # an outline pushed back in depth
def block(n,x0,x1,y0,y1,z0,z1): return prism(n,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],z0,z1)
def frame(a,b):
    t=np.subtract(b,a).astype(float); t/=np.linalg.norm(t); u=np.cross(t,[0,0,1] if abs(t[2])<.9 else [0,1,0]); u/=np.linalg.norm(u); return u,np.cross(t,u)
def rod(n,a,b,r,r2=None,k=14,end="^"):                                                                    # round bar between two points
    u,v=frame(a,b); s=np.arange(k)*2*np.pi/k; return (n+end,*(np.array(c,float)+q*(np.cos(s)[:,None]*u+np.sin(s)[:,None]*v) for c,q in ((a,r),(b,r if r2 is None else r2))))
def disc(n,x,y,z0,z1,r,k=28): return rod(n,(x,y,z0),(x,y,z1),r,k=k)
def ball(n,c,r,tilt=0):
    """Ellipsoid, turned in the picture plane."""
    t=np.linspace(-.985,.985,9); s=np.arange(16)*np.pi/8; w=np.sqrt(1-t*t); a=np.radians(tilt); R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]); r=np.array(r,float)
    return (n+"*",*((np.c_[q*np.cos(s),np.full(16,h),q*np.sin(s)]*r)@R.T+np.array(c,float) for h,q in zip(t,w)))
def tube(n,path,r): return [rod(f"{n}_{i}",a,b,r,k=8,end="~") for i,(a,b) in enumerate(zip(path,path[1:]))]
def loop(c,rx,ry,turn=0,k=22):
    s=np.arange(k+1)*2*np.pi/k; a=np.radians(turn); x,y=rx*np.cos(s),ry*np.sin(s); return np.c_[c[0]+x*np.cos(a)-y*np.sin(a),c[1]+x*np.sin(a)+y*np.cos(a),np.full(k+1,c[2])]
def rounded(x0,x1,y0,y1,r):
    s=np.radians([0,30,60,90]); return [(cx+r*np.cos(a+q),cy+r*np.sin(a+q)) for cx,cy,q in ((x1-r,y0+r,-np.pi/2),(x1-r,y1-r,0),(x0+r,y1-r,np.pi/2),(x0+r,y0+r,np.pi)) for a in s]
def wheel(i,x,z,r,w):                                                                                     # the near side faces -z
    return [disc(f"wheels_{i}",x,r,z,z+w,r),disc(f"hubs_{i}",x,r,z-.8,z,r*.58)]

def car():
    o=[prism("trim_floor",[(-205,24),(205,24),(214,42),(-212,42)],-78,78),prism("body_low",[(-214,40),(-222,62),(-212,80),(-110,96),(150,99),(212,92),(222,64),(216,40)],-86,86),prism("body_cabin",[(-98,95),(-42,141),(82,143),(150,98)],-74,74),
       prism("glass_front",[(-100,98),(-48,139),(-45,139),(-96,98)],-64,64),prism("glass_rear",[(90,138),(145,100),(148,100),(93,139)],-62,62),prism("glass_a",[(-82,99),(-38,135),(16,136),(16,99)],-76,-74),prism("glass_b",[(24,99),(24,136),(76,136),(122,99)],-76,-74),
       block("trim_door",18,20,48,98,-87,-86),block("trim_handle_a",-4,10,84,87,-88,-86),block("trim_handle_b",62,76,84,87,-88,-86),block("lamps_l",-221,-212,64,76,-84,-46),block("lamps_r",-221,-212,64,76,46,84),block("trim_grille",-224,-218,48,62,-40,40),block("tail_l",214,222,66,80,-84,-50),block("tail_r",214,222,66,80,50,84)]
    for i,x in enumerate((-136,136)): o+=[disc(f"trim_arch_{i}",x,34,-86.6,-86,41)]+wheel(f"{i}n",x,-90,33,20)+wheel(f"{i}f",x,68,33,20)
    return o
def truck():
    o=[block("trim_chassis",-210,290,44,70,-70,70),block("cargo",-62,292,72,286,-112,112),prism("body_cab",[(-236,52),(-238,120),(-206,206),(-80,210),(-76,52)],-104,104),prism("glass_front",[(-240,124),(-209,202),(-205,202),(-235,124)],-88,88),prism("glass_side",[(-214,128),(-192,188),(-126,190),(-124,128)],-106,-104),
       block("trim_bumper",-246,-232,42,64,-106,106),block("trim_grille",-242,-236,74,104,-56,56),block("lamps_l",-243,-236,76,96,-96,-64),block("lamps_r",-243,-236,76,96,64,96),block("trim_door",-112,-110,60,196,-105,-104),block("trim_rail",-62,292,72,80,-113,-112),block("trim_mirror",-226,-216,140,174,-124,-116)]
    for i,x in enumerate((-160,150,232)): o+=wheel(f"{i}n",x,-112,44,30)+wheel(f"{i}f",x,82,44,30)
    return o
def bicycle():
    f,r,bb,seat,head=(-54,34,0),(54,34,0),(6,29,0),(19,78,0),(-37,82,0); o=[]
    for i,c in enumerate((f,r)):
        o+=tube(f"wheels_{i}",loop(c,33,33,k=26),2.3)+tube(f"rims_{i}",loop(c,29.6,29.6,k=20),.7)+[rod(f"rims_s{i}{j}",c,(c[0]+29*np.cos(a),c[1]+29*np.sin(a),0),.28,k=6,end="*") for j,a in enumerate(np.arange(12)*np.pi/6)]+[rod(f"rims_h{i}",(c[0],c[1],-4),(c[0],c[1],4),2.4)]
    o+=[rod("body_seat",bb,(20,82,0),1.9),rod("body_top",(18,75,0),(-37,79,0),1.8),rod("body_down",bb,(-39,72,0),2.2),rod("body_head",(-35,87,0),(-40,69,0),2.3)]
    for s in (-3,3): o+=[rod(f"body_cs{s}",(6,29,s*.5),(54,34,s),1.1),rod(f"body_ss{s}",(18,75,s*.5),(54,34,s),1.1),rod(f"body_fk{s}",(-40,70,s),(-54,34,s),1.3)]
    o+=[rod("trim_post",(20,82,0),(22,91,0),1.4),ball("saddle",(23,93,0),(14,3.4,7),4),rod("trim_stem",(-35,87,0),(-33,97,0),1.5),rod("trim_bar",(-34,98,-24),(-34,98,24),1.3)]+[rod(f"saddle_g{s}",(-34,98,s*24),(-27,97,s*26),1.9) for s in (-1,1)]
    return o+[disc("rims_ring",6,29,-6,-5,9),rod("trim_ca",(6,29,-7),(-4,14,-7),1.1),rod("trim_cb",(6,29,7),(16,44,7),1.1),block("trim_pa",-9,1,12.5,15,-17,-8),block("trim_pb",11,21,42.5,45,8,17),rod("trim_chain",(6,38,-5),(54,37,-5),.5,k=6),rod("trim_chain2",(6,20,-5),(54,31,-5),.5,k=6)]
def refrigerator():
    return [block("body",-40,40,4,180,-26,34),block("trim_foot",-37,37,0,4,-22,30),block("doors_top",-40,40,122,179,-33,-27),block("doors_low",-40,40,7,119,-33,-27),block("trim_gap",-39.5,39.5,119,122,-29,-26),block("handles_a",-35,-31.5,128,158,-39,-36),block("handles_b",-35,-31.5,76,113,-39,-36)]+[block(f"handles_s{i}",-35,-31.5,y,y+2.5,-36,-33) for i,y in enumerate((129,154.5,77,109.5))]
def suitcase():
    o=[prism("body",rounded(-23,23,5,68,7),-13,13)]+[block(f"trim_rib{i}",x-.7,x+.7,11,62,-14,-13) for i,x in enumerate((-15,-9,-3,3,9,15))]+[prism("trim_zip",rounded(-23.5,23.5,4.5,68.5,7),-.8,.8)]
    o+=tube("handles",[(-9,68,7),(-9,98,7),(9,98,7),(9,68,7)],1.1)+[rod("handles_grip",(-10,98.5,7),(10,98.5,7),2)]+tube("trim_carry",[(-8,68,-3),(-7,72,-3),(7,72,-3),(8,68,-3)],1.3)
    return o+[disc(f"wheels_{i}",x,3,z-2,z+2,3.4,k=14) for i,(x,z) in enumerate(((-18,-9),(18,-9),(-18,9),(18,9)))]
def traffic_light():
    o=[rod("pole",(0,0,0),(0,52,0),4),prism("body",rounded(-17,17,52,150,5),-11,11)]
    for i,(y,m) in enumerate(((133,"red"),(101,"amber"),(69,"green"))):
        o+=[disc(f"trim_rim{i}",0,y,-12,-11,13.6),disc(f"{m}",0,y,-13,-12,11.6)]+[rod(f"trim_v{i}{j}",(13.2*np.cos(a),y+13.2*np.sin(a),-12),(13.2*np.cos(a),y+13.2*np.sin(a),-23),2.4,k=6,end="~") for j,a in enumerate(np.linspace(.15,np.pi-.15,10))]
    return o
def toilet():
    s=np.arange(28)*np.pi/14; E=lambda y,rx,rz,z:np.c_[rx*np.cos(s),np.full(28,y),z+rz*np.sin(s)]
    return [("body_foot^",E(0,12,21,4),E(4,11,20,4),E(14,9.5,17,5)),("body_bowl^",E(13,10,17,4),E(22,14,21,0),E(31,18.5,26,-3),E(37,19.5,27.5,-4)),("seat^",E(37.2,20.5,28.5,-4),E(40,20,28,-4)),("trim_hole^",E(40.2,14,20,-6),E(40.4,14,20,-6)),("water*",E(40.6,9,12,-5),E(40.7,9,12,-5)),
            prism("seat_lid",np.c_[18.5*np.cos(s),64+23.5*np.sin(s)],20,23),block("tank",-22,22,38,80,25,44),block("tank_lid",-23.5,23.5,80,84,23.5,45),rod("handles",(-17,73,25),(-17,73,22),1.5),rod("handles_b",(-17,73,22),(-9,72,22),1.1)]
def scissors():
    o=[]
    for i,s in enumerate((-1,1)):
        a=np.radians(-s*13); T=lambda p:[(x*np.cos(a)-y*np.sin(a),60+x*np.sin(a)+y*np.cos(a)) for x,y in p]; z=-1.1*i
        o+=[prism(f"blades_{i}",T([(-5*s,-6),(5*s,-6),(6*s,12),(1.5*s,76),(-.5*s,76),(-3*s,10)][::s]),z-1,z),prism(f"handles_n{i}",T([(-4.5,-4),(4.5,-4),(-s*3+3,-24),(-s*3-3,-24)]),z-1.6,z+.4)]
        c=T([(-s*9,-38)])[0]; o+=tube(f"handles_{i}",loop((*c,z-.5),10,17,np.degrees(a)+s*-6),2.7)
    return o+[disc("screw",0,60,-3.6,-2.2,2.6,k=16)]
def sheep():
    o=[ball("wool",(6,62,0),(46,25,23))]; g=np.random.default_rng(3)
    for i,(x,y,z) in enumerate([(-30,66,-12),(-32,56,8),(-14,79,-6),(4,82,-4),(22,80,-6),(40,72,-6),(47,60,-4),(38,50,-14),(18,46,-16),(-4,46,-17),(-22,48,-14),(-10,64,-20),(10,64,-21),(30,62,-18)]): o.append(ball(f"wool_{i}",(x,y,z),g.uniform(13,16,3)))
    for i,(x,z) in enumerate(((-20,-13),(-16,13),(32,-13),(36,13))): o+=[rod(f"legs_{i}",(x,44,z),(x-1,7,z),4.6,3),block(f"trim_hoof{i}",x-5,x+3,0,7,z-3.5,z+3.5)]
    return o+[ball("wool_neck",(-40,76,0),(14,17,13),25),ball("face",(-55,84,0),(17,10.5,9.5),24),ball("wool_cap",(-44,95,0),(10,7,10)),ball("face_e1",(-42,88,-14),(5,4,9)),ball("face_e2",(-42,88,13),(5,4,9)),ball("trim_eye",(-56,89,-9),(1.9,2.2,1.4)),ball("trim_nose",(-70,77,-4),(2.4,2,3)),ball("wool_tail",(54,58,0),(6,11,6),15)]
def teddy_bear():
    o=[ball("fur_body",(0,27,2),(19,23,16)),ball("pads_tummy",(0,25,-8),(12,15,8)),ball("fur_head",(0,62,-1),(18,16,15)),ball("pads_muzzle",(0,56,-14),(8.5,6.5,6)),ball("trim_nose",(0,59.5,-20),(3.2,2.2,1.6)),rod("trim_mouth",(0,57,-20),(0,53.5,-19.6),.5,k=6)]
    for s in (-1,1): o+=[ball(f"fur_ear{s}",(s*14,76,1),(7,7,4)),ball(f"pads_ear{s}",(s*14,76,-2.5),(4.2,4.2,2)),ball(f"trim_eye{s}",(s*6.5,65,-14.5),(1.9,2.1,1.5)),ball(f"fur_arm{s}",(s*22,35,-5),(7,15,7),s*32),ball(f"fur_leg{s}",(s*16,9,-14),(9,9,17)),ball(f"pads_foot{s}",(s*16.5,10,-29),(6.5,7,3))]
    return o+[ball("bow_l",(-5,45,-14),(6,4,2.4),-15),ball("bow_r",(5,45,-14),(6,4,2.4),15),ball("bow_k",(0,45,-15.5),(2.2,2.4,2))]
def plate(n,p,y0,y1): p=np.array(p,float); return (n,*(np.c_[p[:,0],np.full(len(p),y),p[:,1]] for y in (y0,y1)))          # an outline seen from above
def hull(n,st,k=20):
    """Round body along x. st: (x, center y, half height, half depth)."""
    s=np.arange(k)*2*np.pi/k; return (n+"^",*(np.c_[np.full(k,x),y+h*np.cos(s),d*np.sin(s)] for x,y,h,d in st))
def airplane():
    o=[hull("body",[(-1500,400,20,20),(-1440,402,95,90),(-1330,410,160,155),(-1150,415,190,190),(700,415,190,190),(1100,440,150,150),(1400,480,75,70),(1500,500,25,22)]),prism("wings_fin",[(1120,560),(1400,560),(1500,1010),(1370,1010)],-14,14)]
    for i,s in enumerate((-1,1)):
        o+=[plate(f"wings_{i}",[(-330,s*120),(220,s*120),(480,s*1500),(330,s*1500)][::s],330,366),plate(f"wings_t{i}",[(1150,s*60),(1400,s*60),(1510,s*560),(1400,s*560)][::s],500,522),hull(f"engines_{i}",[(-430,260,78,78),(-380,260,88,88),(-180,260,84,84),(-70,265,48,48)])]
        o[-1]=(o[-1][0],*(r+[0,0,s*520] for r in o[-1][1:])); o+=[block(f"glass_{i}{j}",x,x+34,440,490,min(s*183,s*190),max(s*183,s*190)) for j,x in enumerate(range(-1050,900,110))]
    return o+[prism("glass_nose",[(-1420,455),(-1330,540),(-1270,560),(-1290,500),(-1380,455)],-118,118),block("trim_stripe",-1240,1000,385,402,-192,-188)]
def motorcycle():
    o=[]
    for i,x in enumerate((-72,72)): o+=tube(f"wheels_{i}",loop((x,32,0),26,26,k=24),6.5)+[disc(f"rims_{i}",x,32,-3,3,20),disc(f"trim_hub{i}",x,32,-5,5,7)]
    for s in (-7,7): o+=[rod(f"rims_fork{s}",(-72,32,s),(-44,88,s),2.1),rod(f"trim_arm{s}",(72,32,s),(8,38,s),2.6),rod(f"rims_shock{s}",(62,40,s),(44,70,s),2)]
    o+=[block("engine",-20,24,24,52,-13,13),rod("engine_cyl",(-6,50,0),(-16,70,0),10),prism("trim_frame",[(-40,80),(-34,84),(40,66),(40,60),(-20,50)],-5,5),ball("body_tank",(-14,82,0),(26,12,13),-6),prism("seat",[(8,78),(14,84),(50,84),(70,92),(72,88),(52,76),(20,73)],-11,11),prism("body_tail",[(44,74),(84,90),(88,86),(56,66)],-8,8),prism("body_fender",[(-98,50),(-90,63),(-72,68),(-54,63),(-50,58),(-72,63),(-88,58)],-7,7)]
    o+=[rod("trim_bar",(-40,98,-34),(-40,98,34),1.6),rod("trim_stem",(-46,86,0),(-40,98,0),2.5),ball("trim_lamp",(-56,84,0),(8,9,9)),disc("lamps",-62,84,-1,1,1),rod("lamps_face",(-62,84,0),(-65,84,0),7.5),rod("rims_pipe",(-12,30,-15),(50,26,-15),3),rod("rims_muffler",(40,27,-16),(98,36,-16),5.5)]
    return o+[rod(f"trim_grip{s}",(-40,98,s*24),(-37,97,s*36),2.6) for s in (-1,1)]+[rod("tail",(86,88,0),(91,89,0),4)]
def cup():
    s=np.arange(28)*np.pi/14; R=lambda y,r:np.c_[r*np.cos(s),np.full(28,y),r*np.sin(s)]
    return [("body^",R(0,3.5),R(.5,4.0),R(9.5,4.3)),("trim_inside^",R(9.5,3.9),R(9.52,3.9)),("drink^",R(9.52,3.5),R(9.54,3.5))]+tube("body_handle",[(4,8,0),(5.6,8.1,0),(6.8,7.2,0),(7,5.2,0),(6.4,3.4,0),(5.2,2.5,0),(3.9,2.4,0)],.55)
def laptop():
    a=np.radians(15); T=lambda y,z:(y*np.cos(a)+1.6,11.5+y*np.sin(a)+z); q=lambda n,x0,x1,y0,y1,z0,z1:(n,*(np.array([[x0,*T(y0,z)],[x1,*T(y0,z)],[x1,*T(y1,z)],[x0,*T(y1,z)]]) for z in (z0,z1)))
    o=[block("base",-17,17,0,1.6,-12,12),q("lid",-17,17,0,22,-.3,.5),q("screen",-15.8,15.8,1.4,20.8,-.36,-.3),block("trim_pad",-4.5,4.5,1.6,1.66,-11,-5)]
    return o+[block(f"trim_k{i}{j}",-15+j*2.5,-12.9+j*2.5,1.6,1.85,-3+i*2.6,-.9+i*2.6) for i in range(5) for j in range(12)]
def knife(): return [plate("blade",[(-15,-.4),(-12.5,-1.8),(-8,-2.3),(3,-2.3),(3,1.1),(-11,1.1)],.5,.75),plate("handles",[(3,-1.2),(14,-1.5),(15,-.8),(15,1),(14,1.4),(3,1.2)],0,1.4)]+[rod(f"trim_{i}",(x,1.4,0),(x,1.5,0),.35) for i,x in enumerate((6,9,12))]
def skateboard():
    a=np.radians([0,30,60,90]); e=[(28+11*np.cos(t),9.5*np.sin(t)) for t in [*(-a[::-1]),*a[1:]]]; m=[(-x,-z) for x,z in e]
    o=[plate("deck",e+m,9.5,10.7),plate("grip",[(x*.985,z*.97) for x,z in e+m],10.7,10.9)]
    for i,x in enumerate((-20,20)): o+=[block(f"rims_{i}",x-3,x+3,6,9.5,-3,3),rod(f"rims_a{i}",(x,3,-8),(x,3,8),.9)]+[disc(f"wheels_{i}{j}",x,3,z-1.8,z+1.8,3,k=18) for j,z in enumerate((-8,8))]
    return o
SHAPE=dict(airplane=airplane,motorcycle=motorcycle,cup=cup,laptop=laptop,knife=knife,skateboard=skateboard,car=car,truck=truck,bicycle=bicycle,refrigerator=refrigerator,suitcase=suitcase,traffic_light=traffic_light,toilet=toilet,scissors=scissors,sheep=sheep,teddy_bear=teddy_bear)
COLOR={"coffee":([74,44,28],.05),"red":([184,38,34],.15),"blue":([44,84,148],.15),"green":([52,122,74],.15),"yellow":([222,176,46],.15),"white":([232,232,228],.1),"black":([36,37,40],.15),"gray":([128,132,138],.15),"brown":([142,94,56],.95),"cream":([226,214,190],.95),"glass":([62,82,98],.05),"rubber":([34,34,36],.5),"metal":([176,180,186],.1),"bulb":([246,240,214],.05),"lit_red":([255,60,40],.05),"dim_amber":([150,104,30],.05),"dim_green":([30,92,62],.05),"pale_blue":([176,200,210],.05),"teal":([34,124,128],.15)}
MAT=dict(airplane=dict(body="white",wings="metal",engines="metal",glass="glass",trim="blue"),motorcycle=dict(body="red",wheels="rubber",rims="metal",trim="black",engine="gray",seat="black",lamps="bulb",tail="lit_red"),cup=dict(body="teal",trim="white",drink="coffee"),laptop=dict(base="metal",lid="metal",screen="glass",trim="black"),knife=dict(blade="metal",handles="black",trim="metal"),skateboard=dict(deck="oak",grip="black",rims="metal",wheels="cream"),car=dict(body="red",glass="glass",wheels="rubber",hubs="metal",trim="black",lamps="bulb",tail="lit_red"),truck=dict(body="blue",cargo="white",glass="glass",wheels="rubber",hubs="metal",trim="black",lamps="bulb"),bicycle=dict(body="red",wheels="rubber",rims="metal",trim="black",saddle="black"),
 refrigerator=dict(body="white",doors="white",handles="metal",trim="black"),suitcase=dict(body="teal",trim="black",handles="metal",wheels="rubber"),traffic_light=dict(body="yellow",pole="gray",trim="black",red="lit_red",amber="dim_amber",green="dim_green"),toilet=dict(body="white",seat="white",tank="white",trim="gray",water="pale_blue",handles="metal"),
 scissors=dict(blades="metal",handles="red",screw="gray"),sheep=dict(wool="cream",face="black",legs="black",trim="black"),teddy_bear=dict(fur="brown",pads="cream",trim="black",bow="red"))
PAINT=dict(airplane=["body"],motorcycle=["body"],cup=["body"],laptop=["base","lid"],knife=["handles"],skateboard=["deck"],car=["body"],truck=["body"],bicycle=["body"],refrigerator=["body","doors"],suitcase=["body"],traffic_light=["body"],toilet=["body","seat","tank"],scissors=["handles"],sheep=["wool"],teddy_bear=["fur"])
# Real proportions: 10th, 50th and 90th percentile of each side over its longest side. Axes: data (x,y,z) -> mine.
import json,os
FIT=json.load(open(os.environ.get("FITTED",os.path.dirname(os.path.abspath(__file__))+"/fit/entries.json")))
AXIS={n:(dict(width=2,height=1,depth=0) if n in ("chair","laptop","table") else dict(width=0,height=1,depth=2)) for n in FIT}; AXIS["knife"]=dict(width=1,height=0,depth=2)
def spread(noun,axis):
    """How far this side varies in real examples, as multiples of its median. The longest side has no spread in this data, so it keeps the shared guess."""
    if noun not in FIT: return .65,1.5,"guess"
    lo,mid,hi=(q[AXIS[noun][axis]] for q in FIT[noun]["proportions"]); return (.65,1.5,"guess") if mid>.97 else (lo/mid,hi/mid,"data")
def nouns():
    """Every noun gets width, height and depth from its own extent, and its range from real examples where there are any."""
    out={}
    for n,f in SHAPE.items():
        P=np.vstack([np.vstack(p[1:]) for p in f()]); lo,hi=P.min(0),P.max(0); size=hi-lo; mid=(lo+hi)/2; mid[1]=lo[1]
        def parts(v,f=f,size=size,mid=mid): k=np.array([v["object","width"],v["object","height"],v["object","depth"]])/size; return [(p[0],*((q-mid)*k for q in p[1:])) for p in f()]
        out[n]=dict(parts=parts,support=None,under=None,material=MAT[n],paint=PAINT[n],slots={("object",a):(size[i],size[i]*spread(n,a)[0],size[i]*spread(n,a)[1]) for a,i in (("width",0),("height",1),("depth",2))})
    return out
