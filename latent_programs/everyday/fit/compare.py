import sys; from grade import *; from world import scene,local,NOUN
if __name__=='__main__':
    E=json.load(open(__import__('where').FIT+'/entries.json')); print('noun         written: votes, distance | fitted: votes, distance | a real one to its class')
    for n,e in E.items():
        s=np.array(e['size']); df=near(np.vstack([skin(q) for _,q in build(e,-s/2,s/2)])); best=None; P=[[np.asarray(q) for q in p[1:]] for p in local(scene('a '+n)[0])]; size=np.ptp(np.vstack([np.vstack(p) for p in P]),axis=0).max(); P=np.vstack([skin(p,.02*size) for p in P])
        Q=[P,P[:,[1,0,2]]] if n=='knife' else [P]                          # heading and the knife's lying-down pose differ from the data's frame
        for q in Q:
            for k in range(4):
                a=k*np.pi/2; d=near(q@np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]))
                if best is None or np.sort(d)[:5].mean()<np.sort(best)[:5].mean(): best=d
        m=lambda d:np.sort(d[C==N.index(n)])[:5].mean(); J=np.flatnonzero(C==N.index(n))[:8]; real=np.mean([m(near(X[I[j]],j)) for j in J]); print(n.ljust(12),dict(vote(best)),round(m(best),3),'|',dict(vote(df)),round(m(df),3),'|',round(real,3))
