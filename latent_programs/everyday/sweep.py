"""A 3D version of Paint.line: a width carried along a path, in cm. Patterns are shared, unit-free and capped,
so a scene stores a pattern's name and an amount, never its points."""
import numpy as np
from tabby.program import curve
# (distance out, height, width): out is scaled by the part's curve, height by its length, width by its thickness.
PATTERN={
 "pattern_0":[(0,1,1),(0,0,1)],                                                   # plain
 "pattern_1":[(0,1,1),(.06,.75,1),(.25,.5,1),(.56,.25,1),(1,0,1)],                # sweeps out at the end
 "pattern_2":[(0,1,1.5),(.38,.84,1.6),(.2,.5,1.05),(-.04,.15,.68),(.2,0,1.1)],   # knee, ankle, foot
 "pattern_3":[(0,1,1.2),(0,0,.5)],                                                # narrows
 "pattern_4":[(0,1,1.1),(0,.84,.6),(0,.6,1.4),(0,.25,.6),(0,.1,1.2),(0,0,.7)],    # swells and pinches
}
MOST=6
assert all(len(p)<=MOST for p in PATTERN.values())
def ring(w,d,section):
    if section=="square": return np.array([[-w/2,0,-d/2],[w/2,0,-d/2],[w/2,0,d/2],[-w/2,0,d/2]],float)
    a=np.arange(20)*np.pi/10; return np.c_[w/2*np.cos(a),0*a,d/2*np.sin(a)]
def sweep(pattern,foot,height,w,d,out=(0,0),amount=0,section="square"):
    """Level cross-sections from foot to foot+height. `out` is the horizontal direction the pattern leans in."""
    p=np.array(PATTERN[pattern],float)[::-1]; p[:,0]*=amount
    if np.ptp(p[:,0])==0 and np.ptp(p[:,2])==0: q=p[[0,-1]]
    elif len(p)==2: q=p
    else: q=np.c_[curve(p[:,:2],count=5),curve(p[:,[2,2]],count=5)[:,0]]
    q[:,1]=np.clip(q[:,1],0,1)
    return [ring(w*k,d*k,section)+np.array(foot,float)+[out[0]*o,h*height,out[1]*o] for o,h,k in q]
