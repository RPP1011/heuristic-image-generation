"""Draw contact sheets into cache/everyday. Usage: review.py places|people|animals|objects|phrases (one phrase per line in goal/phrases.txt)"""
import os,where; os.makedirs(where.DATA,exist_ok=True)
import sys,time,traceback; from multiprocessing import Pool
import world as W, cv2, numpy as np; from tabby.program import signal
def one(t,size=192):
    try: s=time.time(); im=signal(W.expand(W.scene(t)),size=size).round().astype("u1")[...,::-1].copy(); e=""
    except Exception as x: im=np.full((size,size,3),225,"u1"); e=f"{type(x).__name__}: {x}"; cv2.putText(im,e[:34],(4,90),0,.33,(0,0,200),1)
    im=cv2.copyMakeBorder(im,16,2,1,1,cv2.BORDER_CONSTANT,value=(255,255,255)); cv2.putText(im,t[:30],(3,12),0,.37,(0,0,0),1,cv2.LINE_AA); return im,e
def sheet(T,out,cols=9,procs=4):
    with Pool(procs) as q: R=q.map(one,T,chunksize=2)
    bad=[(t,e) for t,(_,e) in zip(T,R) if e]; c=[r[0] for r in R]; c+=[np.full_like(c[0],255)]*(-len(c)%cols); cv2.imwrite(out,np.vstack([np.hstack(c[i:i+cols]) for i in range(0,len(c),cols)])); return bad
PHR=open(where.GOAL+'/phrases.txt').read().splitlines() if __import__('os').path.exists(where.GOAL+'/phrases.txt') else []
if __name__=="__main__":
    G=dict(places=[n for n in W.NOUN if W.NOUN[n].get("setting")],people=list(W.beings.PEOPLE),animals=[*W.beings.ANIMAL,*W.beings.BIRD],objects=list(W.stock.OBJ)+list(W.things.SHAPE)+list(W.furniture.NOUN))
    for g in sys.argv[1:]:
        T=PHR if g=="phrases" else ["a "+n.replace("_"," ") for n in G[g]]; s=time.time()
        for i in range(0,len(T),63): print(g,i,sheet(T[i:i+63],f"{where.DATA}/{g}_{i//63}.png"),round(time.time()-s),flush=True)
