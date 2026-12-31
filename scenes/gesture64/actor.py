"""A small articulated figure grammar. Joint coordinates are in output pixels."""
import cv2 as cv,numpy as np,math,re
from motif import COLORS

def bgr(s):return tuple(bytes.fromhex(s)[::-1])
def unit(a):return a/max(1.e-6,np.linalg.norm(a))
def blend(c,d,w):return tuple(int(round(v)) for v in np.array(c)*(1-w)+np.array(d)*w)
def palette(seed,text,p):
    rng=np.random.default_rng(seed+99427)
    def pick(s):return str(rng.choice(s.split()))
    skin=pick('88503c d88e64 b96c45 f0b487 764536 e89c6a')
    hair=pick('232133 352832 553634 31262c 7a412c 332b38')
    shirt=COLORS.get(p.get('tone'),pick('22777a c7472e d69a30 2464a5 913a4c 308e97 ef7041'))
    pants=pick('22344a 243947 25485b 3c3c50 394f52 51413c')
    for k,v in COLORS.items():
        if re.search(r'\b'+k+r' (?:t-?shirt|jacket|sweater|shirt|top|coat)\b',text.lower()):shirt=v
        if re.search(r'\b'+k+r' (?:pants|jeans|trousers|shorts)\b',text.lower()):pants=v
    return dict(skin=skin,hair=hair,shirt=shirt,pants=pants,
        long=bool(re.search(r'\b(woman|lady|girl|female)\b',text.lower())),
        band=bool(rng.integers(2)),shoe=pick('f3ead3 192c3a 9c4031 233b47'))

def figure(img,r,front=None):
    pose=np.array(r['xy'],float)
    size=r['scale']
    pal=r['palette']
    skin,hair,shirt,pants,shoe=[bgr(pal[k]) for k in ('skin','hair','shirt','pants','shoe')]
    ink=bgr('202331');cream=bgr('fff0ce')
    def shade(c,w=.29):return blend(c,ink,w)
    def light(c,w=.25):return blend(c,cream,w)
    def coord(a):return tuple(np.rint(a).astype('i'))
    def poly(a,c):cv.fillPoly(img,[np.rint(a).astype('i')],c,lineType=cv.LINE_AA)
    def ellipse(a,rx,ry,c,deg=0):
        cv.ellipse(img,coord(a),(max(1,round(rx*size)),max(1,round(ry*size))),deg,0,360,c,-1,cv.LINE_AA)
    def line(a,b,w,c):cv.line(img,coord(a),coord(b),c,max(1,round(w*size)),cv.LINE_AA)
    def tube(a,b,wa,wb,c):
        v=unit(b-a);n=np.array([-v[1],v[0]])
        if n[0]<0:n=-n
        x=n*size*wa;y=n*size*wb
        ellipse(a,wa,wa,c);ellipse(b,wb,wb,c)
        poly([a-x,b-y,b+y,a+x],c)
        poly([a+x*.45,b+y*.38,b+y,a+x],shade(c,.22))
        line(a-x*.65,b-y*.68,.016,light(c,.23))
    nose=pose[0];neck=pose[1:3].mean(0);hips=pose[7:9].mean(0)
    facing=r['face']
    def arm(j):
        a,e,w=pose[1+j],pose[3+j],pose[5+j]
        c=skin if j==0 else shade(skin,.13)
        tube(a,e,.104,.076,c);tube(e,w,.078,.048,c)
        tip=a*.49+e*.51
        tube(a,tip,.128,.114,shirt if j==0 else shade(shirt,.16))
        line(tip+unit(e-a)*size*.014,tip+unit(e-a)*size*.018,.17,shade(shirt,.15))
        palm=w+unit(w-e)*.044*size
        ellipse(palm,.068,.063,c)
        ellipse(palm+np.array([-.024,-.025])*size,.035,.022,light(c))
        line(palm+np.array([.022,.025])*size,palm+np.array([-.012,.032])*size,.009,shade(c))
    def leg(j):
        a,k,f=pose[7+j],pose[9+j],pose[11+j]
        c=pants if j==0 else shade(pants,.36)
        tube(a,k,.156,.107,c);tube(k,f,.105,.071,c)
        toe=f+np.array([facing*.217,.06])*size
        heel=f+np.array([-facing*.048,.053])*size
        tube(heel,toe,.091,.062,shoe)
        line(heel+[0,.077*size],toe+[0,.058*size],.039,cream)
        line(f+[facing*.036*size,0],f+[facing*.087*size,.059*size],.021,light(shoe,.65))
    if front is not None:
        arm(front);return
    leg(1);arm(1);leg(0)
    s=unit(pose[1]-pose[2])
    if np.linalg.norm(s)<.5:s=np.array([1.,0.])
    sw=max(.19*size,.5*np.linalg.norm(pose[1]-pose[2])+.06*size)
    hw=max(.19*size,.5*np.linalg.norm(pose[7]-pose[8])+.085*size)
    a=neck+s*sw;b=neck-s*sw;c=hips-s*hw;d=hips+s*hw
    ellipse(hips,hw/size,.148,pants)
    tube(neck,hips,.191,.18,shirt)
    poly([a,b,c,d],shirt)
    poly([a,d,d*.72+c*.28,neck*.4+hips*.6],shade(shirt,.26))
    line(c,d,.041,shade(shirt))
    if pal['band']:
        line(a*.63+d*.37,b*.63+c*.37,.052,light(shirt,.73))
        line(a*.56+d*.44,b*.56+c*.44,.018,light(shirt,.76))
    line(b*.88+c*.12,b*.43+c*.57,.018,light(shirt))
    v=unit(nose-neck)
    center=neck+v*np.clip(np.linalg.norm(nose-neck),.27*size,.48*size)
    center-=np.array([facing*.047,0])*size
    tube(neck,center,.095,.116,shade(skin,.18))
    if pal['long']:
        ellipse(center+[-.078*facing*size,.045*size],.173,.223,hair)
        ellipse(center+[-.152*facing*size,.17*size],.103,.166,hair,-facing*17)
    ellipse(center,.161,.213,skin)
    def at(x,y):return center+np.array([facing*x,y])*size
    poly([at(.112,-.045),at(.207,.04),at(.096,.063)],skin)
    poly([at(-.13,-.12),at(-.024,.12),at(.072,.2),at(-.1,.147)],shade(skin,.22))
    ellipse(at(-.043,-.115),.173,.129,hair)
    ellipse(at(-.13,-.025),.066,.119,hair)
    ellipse(at(-.086,.039),.039,.049,skin)
    ellipse(at(.07,.001),.012,.014,ink)
    line(at(.048,-.043),at(.099,-.035),.013,shade(hair))
    line(at(.091,.111),at(.136,.097),.01,shade(skin,.55))
    line(at(-.131,-.173),at(-.014,-.208),.02,light(hair,.22))
    arm(0)
