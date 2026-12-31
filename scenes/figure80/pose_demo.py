from tailor import *
from gesture import atlas
from actor import palette,figure
from plan import read
a=atlas()
cases=['person standing','man walking','woman playing tennis','man skiing','soccer player']
out=np.full((len(cases)*310,6*235,3),232,'uint8')
for j,w in enumerate(cases):
    xy,r=atlas().select(w,None,16+j,set(),False)
    print(w,xy.min(0),xy.max(0),np.linalg.norm(xy[1:3].mean(0)-xy[7:9].mean(0)))
    size=min(176/(np.ptp(xy[:,0])+.74),276/(np.ptp(xy[:,1])+.74))
    xy=(xy-(xy.min(0)+xy.max(0))*.5)*size+[118,158]
    r.update(xy=xy.tolist(),scale=size,palette=palette(21+j,w,{}),face=1 if xy[0,0]>=xy[1:3,0].mean() else -1)
    for i,m in enumerate(METHODS):
        img=out[310*j:310*(j+1),235*i:235*(i+1)]
        cv.putText(img,m,(6,19),cv.FONT_HERSHEY_SIMPLEX,.5,(38,59,59),1,cv.LINE_AA)
        if i:
            r.update(style80=m,patterns=library().retrieve(xy,r['images']))
            draw_figure(img,r)
        else:figure(img,r)
cv.imwrite('demo.jpg',out)
