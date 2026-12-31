"""Alternative object grammar. Move shared contour vertices with a sampled displacement field."""
from motif import *
def get_db(path='press.zip'):
    with zipfile.ZipFile(path) as z:return json.loads(z.read('press.json'))
def compile_paths(mask,simplify=1.):
    shapes=[]
    for c in cv.findContours(mask.astype('uint8'),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(c)<10:continue
        c=cv.approxPolyDP(c,simplify,True)
        if len(c)>=3:shapes.append(c.reshape(-1,2).tolist())
    return shapes
def strokes(a):
    from acquire import filename
    from catalog import polygon
    from fit import sign
    img=cv.imread(str(filename(a['image_id'])),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    x,y,w,h=a['bbox']
    size=192
    H,W=img.shape[:2]
    crop=sum([x<2,y<2,x+w>W-2,y+h>H-2])
    transform=np.array([[(size-5)/w,0,2-(size-5)*x/w],[0,(size-5)/h,2-(size-5)*y/h]])
    tile=cv.warpAffine(img,transform,(size,size),borderMode=cv.BORDER_REPLICATE)
    m=polygon(a,size)
    reflected=sign(polygon(a,96))
    if reflected:m=m[:,::-1].copy();tile=tile[:,::-1].copy()
    # Extrapolate only inside the smoothing footprint. The result is converted to polygons.
    graylevel=gray(tile).astype('f')
    l=blur(graylevel*m,1.25)/np.maximum(.0001,blur(m.astype('f'),1.25))
    brightness=l[m>0]
    paths=[compile_paths(m,.84)]
    for q in [.12,.33,.62,.85]:
        limit=np.quantile(brightness,q)
        z=((l>limit)&(m>0)).astype('uint8')
        paths.append(compile_paths(cv.medianBlur(z,3),1.28))
    return dict(annotation=a['id'],image=a['image_id'],ratio=w/h,flip=reflected,
        paths=paths,quality=round(float(.3*np.log(max(1,a['area']))-.95*crop+.018*min(45,brightness.std())-.08*len(paths[0])),5))
def fit():
    from plan import read,sha
    selected=read('selected')
    groups=read('groups')
    out={}
    for name,blocks in selected.items():
        lookup={r['id']:r for g in groups[name] for r in g['rows']}
        out[name]=[]
        for b in blocks:
            records=[strokes(lookup[k]) for k in b]
            # Choose a legible, less truncated subset on the training data alone.
            records=sorted([v for v in records if v['paths'][0]],key=lambda r:-r['quality'])
            assert len(records)>=2
            out[name].append(records[:3])
    data=json.dumps(out,separators=(',',':'),sort_keys=True).encode()
    with zipfile.ZipFile('press.zip','w') as z:z.writestr(zipfile.ZipInfo('press.json',date_time=(2020,1,1,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(sum(len(r) for a in out.values() for r in a),len(data),sha(data),'FITTED')
def outline_program(archive,plan):
    q=copy.deepcopy(plan)
    for i,p in enumerate(q['layers']):
        rng=np.random.default_rng(plan['seed']+1237+i)
        records=archive[p['kind']][p['view']]
        j=int(np.argmax([v['quality']+rng.gumbel()*.51 for v in records]))
        p.update(plate=j,source=records[j]['image'],annotation=records[j]['annotation'],
                 phase=float(rng.uniform(0,2*math.pi)))
    return q
def trace(paths,layer,dims,amount=1.):
    w,h=dims
    a,b,c=layer['shape']
    phase=layer['phase']
    result=[]
    for level in paths:
        contours=[]
        for part in level:
            u,v=np.asarray(part,dtype='f').T/191.-.5
            # Taper the displacement near the plate boundary.
            du=.048*a*v+.027*b*np.sin(6*v+phase)+.025*c*np.cos(4*u+2*v+phase)
            dv=.040*b*u+.023*a*np.sin(6*u+phase)+.022*c*np.cos(5*v+phase)
            X=(u+amount*du)*w
            Y=(v+amount*dv)*h
            if layer['mirror']:X=-X
            angle=layer['turn']*math.pi/180.
            x=X*np.cos(angle)-Y*np.sin(angle)+w*.64
            y=X*np.sin(angle)+Y*np.cos(angle)+h*.64
            contours.append(np.rint(np.column_stack([x,y])).astype(np.int32))
        result.append(contours)
    return result
def draw_plate(db,archive,p,ink,style):
    row=db['classes'][p['kind']][p['view']]
    src=archive[p['kind']][p['view']][p['plate']]
    ratio=np.clip(src['ratio']*np.exp(.12*np.dot(row['aspect'][1:],p['shape'])),.14,7)
    d=p['extent']*1024
    w=max(12,round(d*min(1,ratio)));h=max(12,round(d*min(1/ratio,1)))
    levels=trace(src['paths'],p,(w,h),0. if style=='rigid' else 1.)
    m=np.zeros((round(1.28*h),round(1.28*w)),np.uint8)
    cv.fillPoly(m,levels[0],255,cv.LINE_AA)
    # The outer silhouette and internal cuts share one continuous coordinate transform.
    if style=='ink':
        field,lab,_=object_grid(row,p)
        lum=resize(lab[:,:,0],192)
        lum=np.clip(np.rint((lum-np.median(lum))/24+2),0,4).astype(np.uint8)
        if p['mirror']:lum=lum[:,::-1]
        idx=cv.resize(lum,(m.shape[1],m.shape[0]),interpolation=cv.INTER_NEAREST)
    else:
        idx=np.zeros_like(m)
        for j,contours in enumerate(levels[1:],1):
            if contours:cv.fillPoly(idx,contours,j)
    # Draw from the group's color statistics, never the selected source's RGB pixels.
    f=delta(row,'surface',p['surface'],(-1,),1.)
    lab=np.mean(f[96*96:].reshape(-1,2),axis=0)
    raw=cv.cvtColor(rgbbyte(np.array([[[152,128+lab[0]*2.2,128+lab[1]*2.2]]])),cv.COLOR_Lab2BGR)[0,0]
    tone=color(COLORS[p['tone']]) if p['tone'] else raw.astype('f')
    ink=np.asarray(ink,'f')
    warm=np.array([205,236,250],'f')
    inks=rgbbyte([ink,ink*.54+tone*.46,tone,.60*tone+.40*warm,.12*tone+.88*warm])
    data=inks[idx]
    pen=max(1,round(d*.0036))
    if style!='ink':
        for level in [1,3]:
            if levels[level]:cv.polylines(data,levels[level],True,tuple(map(int,ink)),pen,cv.LINE_AA)
    outer=cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pen+1,2*pen+1)))
    data[m<128]=ink
    return data,outer.astype('f')/255.
def render_press(db,archive,plan,style='press'):
    import motif
    return motif.render(db,plan,style,paint_object=lambda db,p,ink,style:draw_plate(db,archive,p,ink,style))
if __name__=='__main__':fit()
