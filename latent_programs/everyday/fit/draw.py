import sys,json; import os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import numpy as np,cv2; import world as W; from noun_fit import build; from tabby.program import signal
LONG=dict(airplane=3000,car=440,chair=88,knife=30,lamp=60,laptop=35,motorcycle=210,cup=12,skateboard=80,table=140)   # the data has no real sizes, so this one number per noun is supplied
GRAY=([150,152,156],[120,122,128],[92,94,100],[168,168,166],[110,104,98],[135,138,142]); W.MATERIAL.update({f"g{i}":(list(c),.2) for i,c in enumerate(GRAY)})
def solids(E):
    s=np.array(E['size']); k=LONG[E['noun']]/s.max(); s=s*k; out=[]
    for i,(p,R) in enumerate(build(E,[-s[0]/2,0,-s[2]/2],[s[0]/2,s[1],s[2]/2])): out.append((f"p{p}_{i}"+("" if len(R[0])==4 else "^"),*R))
    return out
def obj(E,mat=None):
    P=solids(E); k='fit_'+E['noun']; W.NOUN[k]=dict(parts=lambda v:P,support=None,under=None,material={},slots={}); return dict(kind=k,v={},material={f"p{p['part']}":(mat or {}).get(str(p['part']),f"g{p['part']%6}") for p in E['parts']},why=[],at=np.zeros(3),on=None)
def image(E,turn=30,size=800,mat=None,room=False): return signal(W.expand([obj(E,mat)],turn=turn,room=room),size=size).round().astype('u1')
if __name__=='__main__':
    F=json.load(open(sys.argv[1] if len(sys.argv)>1 else where.FIT+'/entries.json')); rows=[]
    for n,E in F.items():
        ims=[]
        for t in (30,120,210):
            im=image(E,t,300)[...,::-1].copy(); ims.append(im)
        cv2.putText(ims[0],n,(6,18),0,.55,(0,0,160),1,cv2.LINE_AA); rows.append(np.hstack(ims))
    cv2.imwrite('fitted.png',np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)]))
