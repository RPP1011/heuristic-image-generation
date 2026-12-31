"""Seeded landscape and interior drawing primitives. No appearance database."""
from mathops import *
PALETTES=[
['96c7c9','f5deb2','d08b62','43635c','203e46','ffbe51'],
['8ba8b5','f9dfbe','d77550','3d6372','25374d','ffe195'],
['d8b8a3','fae4bb','b85d38','7e6758','343338','f99b46'],
['8fae91','f6e6bd','bca75f','416963','193b42','dd6b48'],
['c1c5ba','fff2d8','cf9385','796986','353e52','edbd64']]
def bgr(h):return tuple(bytes.fromhex(h)[::-1])
def blend(a,b,s):return tuple(map(int,np.array(a)*(1-s)+np.array(b)*s))
def paint(plan):
    r=np.random.default_rng(plan['seed']+501)
    t=plan['setting']
    k=int(r.integers(len(PALETTES)))
    if t=='field':k=int(r.choice([0,3]))
    if t in ('coast','snow'):k=int(r.choice([0,1]))
    p=PALETTES[k] if not plan['night'] else ['132740','627089','425b7a','30415e','182238','f8e2a6']
    sky,haze,hill,forest,ink,sun=map(bgr,p)
    if t=='paper':sky=blend(sky,haze,.66)
    canvas=np.zeros((1024,1024,3),np.uint8)
    canvas[:]=np.linspace(sky,haze,1024)[:,None]
    def line(a,b,c,w=1):cv.line(canvas,a,b,c,w,cv.LINE_AA)
    def box(x,y,w,h,c):cv.rectangle(canvas,(x,y),(x+w,y+h),c,-1)
    def oval(x,y,w,h,c):cv.ellipse(canvas,(x,y),(w,h),0,0,360,c,-1,cv.LINE_AA)
    def poly(points,c):cv.fillPoly(canvas,[np.array(points,np.int32)],c,lineType=cv.LINE_AA)
    def hillband(y,height,c):
        xs=np.arange(0,1025,4)
        knots=r.normal(0,height,9)
        noise=np.interp(xs,np.arange(0,1025,128),knots)
        edge=(noise+y+height*.11*r.normal(size=len(xs))).astype(int)
        poly(list(zip(xs,edge))+[(1024,1024),(0,1024)],c)
        return edge
    cx=int(r.choice([221,820])+r.integers(-86,87))
    cy=int(r.integers(130,360))
    if t in ('field','snow','town','sky','coast'):
        oval(cx,cy,108,108,sun)
        if plan['night']:
            for _ in range(105):
                x,y=map(int,r.integers(0,[1024,540]));oval(x,y,1,1,haze)
        else:
            for _ in range(16):
                x,y=map(int,r.integers(0,[1024,464]))
                w=int(r.integers(55,210))
                oval(x,y,w,int(r.integers(2,9)),blend(haze,sky,.15))
    if t in ('field','coast','snow','sky'):
        snow=t=='snow'
        hillband(460 if snow else 525,95 if snow else 55,blend(haze,forest,.31))
        hillband(570,68,blend(forest,haze,.54))
        edge=hillband(665,42,blend(forest,haze,.28))
        for _ in range(150):
            x=int(r.integers(1024))
            y=int(edge[x//4]+20)
            h=int(r.integers(28,132))
            c=blend(forest,ink,float(r.random()*.55))
            if t=='sky':continue
            if snow or r.random()<.35:
                poly([(x-h*.21,y),(x,y-h),(x+h*.21,y)],c)
            else:
                oval(x,y-h//2,h//3,h//2,c)
        if t=='coast':
            box(0,661,1024,370,blend(forest,sky,.58))
            for _ in range(450):
                x=int(r.integers(1024));y=int(r.integers(670,1025));w=int(r.integers(6,150))
                line((x,y),(x+w,y),blend(sun if abs(x-cx)<125 else sky,forest,r.random()),int(r.integers(1,4)))
        elif t!='sky':
            hillband(728,22,blend(haze,hill,.10 if snow else .57))
            hillband(856,31,blend(haze,sky,.25) if snow else blend(hill,forest,.37))
            if not snow:
                for _ in range(280):
                    x=int(r.integers(1024));y=int(r.integers(827,1040))
                    line((x,y),(x+int(r.integers(-6,12)),y-int(r.integers(3,27))),blend(forest,hill,r.random()),2)
    if t=='town':
        for row in range(2):
            x=-20
            while x<1024:
                w=int(r.integers(50,153));h=int(r.integers(145,520-row*110))
                top=735-h;wall=blend(forest,sky,r.uniform(.12,.62) if row else r.uniform(.59,.88))
                box(x,top,w,h,wall)
                box(x,top,w,5,blend(wall,ink,.28))
                if row:
                    for a in range(x+9,x+w-12,25):
                        for b in range(top+16,710,41):
                            box(a,b,13,24,blend(wall,ink,.42) if r.random()<.75 else blend(wall,sun,.72))
                x+=w
        box(0,735,1024,59,blend(haze,ink,.25))
        box(0,795,1024,235,blend(ink,haze,.25))
        for x in range(-50,1024,240):box(x,917,174,6,haze)
    if t=='home':
        box(0,0,1024,1024,blend(haze,hill,.12))
        side=0 if cx<512 else 658
        box(side,82,354,553,forest);box(side+13,95,328,527,sky)
        oval(side+96,164,44,44,sun)
        for i in range(15):
            x=side+16+int(r.integers(266));h=int(r.integers(90,270))
            box(x,615-h,42,h,blend(forest,sky,r.random()*.85))
        for y in [267,439]:box(side,y,354,10,forest)
        box(side+173,90,12,543,forest);box(side-14,631,382,17,ink)
        box(0,750,1024,274,blend(hill,haze,.46))
        for j in range(-4,6):line((512+110*j,750),(512+213*j,1024),hill,3)
        for y in (752,810,889,994):line((0,y),(1024,y),hill,2)
    if t=='paper':
        rad=int(r.integers(255,470))
        oval(512,478,rad,rad,blend(haze,sun,.34))
        line((0,787),(1024,787),blend(ink,haze,.66),2)
    return canvas,ink
def finish(canvas,seed):
    r=np.random.default_rng(seed+191)
    noise=r.standard_normal((1024,1024),dtype='f')*3.8+resize(r.standard_normal((96,96),dtype='f'),1024)*1.6
    return rgbbyte(canvas.astype('f')+noise[:,:,None])
