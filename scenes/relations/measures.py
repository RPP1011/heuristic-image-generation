"""External image criteria fixed before inspecting the detections."""
import numpy as np


def spatial(boxes,expected,threshold=.30):
    a,r,b=expected
    if not all(k in boxes and boxes[k][4]>=threshold for k in (a,b)):
        return dict(both=False,passed=False)
    (x,y,u,v,_),(i,j,k,l,_)=[boxes[label] for label in (a,b)]
    w,h,W,H=u-x,v-y,k-i,l-j
    dx=(x+u-i-k)/max(1,w+W)
    dy=(y+v-j-l)/max(1,h+H)
    overlap=max(0,min(u,k)-max(x,i))*max(0,min(v,l)-max(y,j))
    cover=overlap/max(1,w*h)
    touch=overlap/max(1,min(w*h,W*H))
    # Screen-space proxies. A rider and a vehicle can overlap without a valid pose.
    tests=dict(left=dx<-.50,right=dx>.50,above=dy<-.50,below=dy>.50,
               beside=abs(dx)>.60 and touch<.15,inside=cover>=.50 and w*h<W*H,
               on=abs(dx)<.72 and -.25<(j-v)/H<.20 and dy<-.25,
               ride=abs(dx)<.72 and dy<-.10 and touch>.04,
               hold=touch>.04)
    if r not in tests:return dict(both=True,passed=None)
    return dict(both=True,passed=bool(tests[r]),dx=dx,dy=dy,cover=cover,touch=touch)


def group_interval(deltas):
    # Each row is one complete contrast pair, averaging the two common seeds.
    vals=np.array(deltas,dtype=float)
    rng=np.random.default_rng(140)
    changes=rng.choice(vals,size=(10000,len(vals))).mean(1)
    return np.percentile(changes,[2.5,97.5]).tolist()
