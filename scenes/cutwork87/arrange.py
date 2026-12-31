"""Fit a single similarity transform to each group. Emit the transform of every part."""
import numpy as np,copy
ARMS=['unfiltered','separate','linked','placed','lit','cutwork']
def arrange(program,method):
    p=copy.deepcopy(program)
    ls=p['layers'];n=len(ls)
    p['method']=method
    if method not in ARMS:raise ValueError(method)
    if not n:return p
    rng=np.random.default_rng(p['seed']+871081)
    groups={}
    for j,l in enumerate(ls):groups.setdefault(j if method=='separate' else l['group'],[]).append(j)
    count=len(groups)
    slots={s['layer']:s['box'] for s in (p['layout'] or {}).get('slots',[])}
    rel=p['query']['relation']
    # The same observation can move and scale but its constituent limbs and objects cannot drift.
    for k,ix in enumerate(groups.values()):
        r=np.array([ls[j]['rect'] for j in ix],float)
        lo=r[:,:2].min(0);hi=(r[:,:2]+r[:,2:]).max(0)
        span=hi-lo;D=max(span);wh=span/D
        ar=np.maximum(.1,wh)
        cols=min(count,3);rows=int(np.ceil(count/cols))
        x=(k%cols+.5)/cols
        d=min(.792,.86/(ar[0]*cols),.83/(ar[1]*rows))
        floor=.825 if rows==1 else .47+.46*(k//cols)
        y=floor-d*wh[1]*.5
        if count==1:x+=rng.uniform(-.043,.043);y=.53+rng.uniform(-.037,.037)
        z=floor
        if method not in ('separate','linked'):
            usable=[slots[j] for j in ix if j in slots]
            if usable:
                v=np.array(usable);a=(v[:,:2]-v[:,2:]/2).min(0);b=(v[:,:2]+v[:,2:]/2).max(0)
                size=float(max(b-a))
                # Preserve a readable subject even for very distant examples.
                ratio=.55 if count>1 else .37
                d=d*(1-ratio)+ratio*np.clip(size,d*.5,min(d*1.3,.91))
                x=x*.37+.63*(a[0]+b[0])*.5
                foot=b[1]
                y=y*.29+.71*(foot-d*wh[1]/2)
                z=float(b[1])
            if count==2 and rel:
                if rel in ('front','back'):
                    close=(k==0)==(rel=='front')
                    d=.665 if close else .423
                    x=.325 if k==0 else .675
                    y=(.86 if close else .6)-.5*d*wh[1]
                    z=1.1 if close else .12
                if rel in ('beside','left','right'):
                    x=.26 if (k==0)!=(rel=='right') else .74
                    d=min(.72,.452/ar[0]);y=.77-.5*d*wh[1];z=.77
                if rel in ('above','below'):
                    top=(k==0)==(rel=='above')
                    d=min(.745,.436/ar[1]);x=.5
                    y=.493+(-1 if top else 1)*d*wh[1]*.5;z=.4 if top else .9
        base=np.clip([x,y],.025+d*wh*.5,.975-d*wh*.5)
        unit=d/D
        for row,j in zip(r,ix):
            pos=base+(row[:2]+row[2:]*.5-(hi+lo)*.5)*unit
            ls[j].update(x=round(float(pos[0]),7),y=round(float(pos[1]),7),extent=round(float(unit*max(row[2:])),7),
                depth=round(float(z),6),block=k)
    return p
