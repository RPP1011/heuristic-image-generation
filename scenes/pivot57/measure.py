"""Measure true rendered geometry before background/grain, independent of recognition."""
from pivot import *
def inspect(p,W,m):
    person,q=p['layers']
    A=W.shapes[str(person['person'])]
    actor=support(A)
    planes=[]
    for src,r in zip([actor,m],[person,q]):
        x,y,w,h=r['rect']
        plane=np.zeros((1024,1024),np.uint8)
        plane[y:y+h,x:x+w]=cv.resize(src[:,::-1] if p['flip'] else src,(w,h))>.5
        planes.append(plane)
    a,b=planes
    assert a.any() and b.any()
    d=cv.distanceTransform(1-b,cv.DIST_L2,5)
    x,y,w,h=person['rect']
    u,v=(np.array(A['points'][p['fit']['joint']])-A['box'][:2])/A['box'][2:]
    cx=x+(1-u if p['flip'] else u)*w;cy=y+v*h
    yy,xx=np.where(b*(1-a))
    gap=float(np.hypot(xx-cx,yy-cy).min()) if len(xx) else 10*max(w,h)
    return dict(gap=round(float(d[a>0].min()/max(w,h)),6),joint=round(gap/max(w,h),6),
                hidden=round(float((a&b).sum()/b.sum()),6),area=int((b*(1-a)).sum()))
def main():
    atlas=Atlas();W=Wardrobe();db=model()
    arm=['pivot','center','apart','stencil']
    traces={m:read('focus_'+m) for m in arm}
    stats={m:{} for m in arm}
    for row in read('focus')[::2]:
        for j,seed in enumerate(row['seeds']):
            k=f"{row['index']:02d}-{j}"
            p,pic=program(db,atlas,W,row['text'],seed,'pivot')
            for m in arm:
                r=traces[m][k]
                for layer,other in zip(p['layers'],r['layers']):layer['rect']=other['rect']
                mask=support(W.shapes[str(p['layers'][1]['object'])]) if m=='stencil' else pic[1]
                stats[m][k]=inspect(p,W,mask)
    summary={}
    for m,items in stats.items():
        assert len(items)==96
        summary[m]=dict(near_joint=sum(v['joint']<=.03 for v in items.values()),
                        near_person=sum(v['gap']<=.03 for v in items.values()),
                        median={key:round(float(np.median([v[key] for v in items.values()])),6) for key in next(iter(items.values()))})
    save('contact',dict(summary=summary,rows=stats))
    print(summary,'MEASURED')
if __name__=='__main__':main()
