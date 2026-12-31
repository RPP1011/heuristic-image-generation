"""Small printmaking grammar. Each operation is clipped to one semantic region."""
import cv2 as cv,numpy as np

# RGB pairs in light and shadow. Group labels share an operation.
INK={}
def register(names,style,light,dark):
    for w in names.split():INK[w]=(style,light,dark)
register('sky','cloud','80bfdb','f7eacb')
register('water sea river','wave','68c4c9','23547a')
register('tree bush','leaves','769c72','183e46')
register('grass playingfield','grass','b2c765','487f60')
register('plant flower','bloom','9bbc72','327554')
register('mountain hill','ridge','8ea7b6','48627a')
register('snow','drift','fffdf6','afcddc')
register('sand dirt gravel rock','grain','efc994','b97953')
register('road pavement railroad','paving','828794','434f60')
register('building house skyscraper','windows','ebb784','90565a')
register('roof tent','tiles','d58b61','8b3c3c')
register('bridge fence railing net','grid','7a94a4','364454')
register('wall ceiling window door mirror light paper','panels','f1dfcb','bea999')
register('cardboard stairs floor table wood platform','planks','deb78c','976355')
register('curtain blanket pillow towel bed cloth carpet rug banner','cloth','c28d90','84405a')
register('cabinet shelf counter furniture','shelves','ddac75','875946')
register('food fruit','grain','efc455','c5553f')
DEFAULT=('grain','d6c9b8','94847c')
def bgr(s):
    return np.array(list(bytes.fromhex(s))[::-1],dtype='f')
def paint_region(b,sty,region,c,seed):
    rng=np.random.default_rng(seed)
    r=rng.integers
    def color(v):return tuple(map(int,np.clip(c+v,0,255)))
    def rect(x,y,w,h,v):cv.rectangle(b,(x,y),(x+w,y+h),color(v),-1)
    def oval(x,y,w,h,v):cv.ellipse(b,(x,y),(w,h),0,0,360,color(v),-1,cv.LINE_AA)
    def path(pts,v,width=2):cv.polylines(b,[np.int32(pts)],False,color(v),width,cv.LINE_AA)
    def points(count):
        idx=np.flatnonzero(region)
        for i in rng.choice(idx,max(1,int(count*len(idx)/16384))):
            yield int(i%128*8+r(8)),int(i//128*8+r(8))
    if sty=='cloud':
        for x,y in points(18):
            w=int(r(44,184))
            for d in [-.63,0,.5]:
                oval(x+round(d*w),y-round((1-abs(d))*w*.16),round(.52*w),round(w*rng.uniform(.12,.26)),48)
            rect(x-w,y,2*w,6,54)
    elif sty in ('wave','drift','grain','grass','leaves','bloom'):
        count={'wave':1200,'drift':130,'grain':2800,'grass':3100,'leaves':1800,'bloom':1000}[sty]
        for x,y in points(count):
            v=int(r(-36,44))
            if sty=='wave':
                w=int(r(8,55))
                path([(x,y),(x+w//2,y-2),(x+w,y)],v+(70 if r(7)==0 else 0),int(r(1,5)))
            elif sty=='drift':oval(x,y,int(r(20,120)),int(r(1,7)),v+10)
            elif sty=='grain':oval(x,y,int(r(1,7)),int(r(1,4)),v)
            elif sty=='grass':path([(x-4,y-7),(x,y),(x+6,y-int(r(6,18)))],v)
            else:
                w=int(r(4,30))
                oval(x,y,w,w,v)
                oval(x-3,y-w//3,w//2,w//3,v+14)
                if sty=='bloom' and r(3)==1:cv.circle(b,(x,y),int(r(5,13)),(105,146,249),-1,cv.LINE_AA)
    elif sty=='ridge':
        for x,y in points(110):
            w=int(r(20,112))
            cv.fillConvexPoly(b,np.int32([(x,y),(x+w,y+2*w),(x+w//2,y+w)]),color(int(r(-50,56))),cv.LINE_AA)
    elif sty in ('windows','shelves'):
        x=-50
        while x<1024:
            w=int(r(62,156));t=int(r(-34,48));d=int(r(16,32))
            rect(x,0,w,1024,t);rect(x,0,w//5,1024,t-22)
            for y in range(int(r(d)),1024,d):
                if sty=='shelves':rect(x,y,w,5,t-47)
                for j in range(x+w//5+6,x+w-9,18):
                    if r(7)>0:rect(j,y,10,d-8,t+(58 if r(4)==0 else -77))
            x+=w
    elif sty in ('grid','tiles','cloth','planks','panels'):
        d={'grid':36,'tiles':23,'cloth':16,'planks':55,'panels':154}[sty]
        for y in range(0,1024,d):
            rect(0,y,1024,2,-27)
            for x in range((y//d%2)*d,1024,d*2):rect(x,y,2,d,-27)
    elif sty=='paving':
        for x,y in points(800):oval(x,y,int(r(1,9)),1,int(r(-35,30)))
        for x in range(0,1024,145):rect(x,824,87,8,123)

def surface(p):
    labels=np.array(p['grid'],dtype='uint8')
    # Preserve narrow features while softly rounding pixel steps.
    labels=cv.medianBlur(labels,3)
    mask=cv.resize(labels,(1024,1024),interpolation=cv.INTER_NEAREST)
    out=np.zeros((1024,1024,3),np.uint8)
    for i in np.unique(labels):
        sty,a,b=p['materials'][str(i)]
        c,d=bgr(a),bgr(b)
        line=c+(d-c)*np.linspace(0,1,1024,dtype='f')[:,None]
        buf=np.repeat(line.astype('uint8')[:,None,:],1024,axis=1)
        paint_region(buf,sty,labels==i,(c+d)/2,p['seed']+int(i)*919)
        cv.copyTo(buf,cv.compare(mask,int(i),cv.CMP_EQ),out)
    return cv.GaussianBlur(out,(9,9),1.65)
