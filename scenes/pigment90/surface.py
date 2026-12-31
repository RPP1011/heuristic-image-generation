"""Render a local surface operator from a palette, luminance and silhouette."""
import numpy as np,cv2 as cv
def extent(mask):
    field=cv.distanceTransform(np.pad((mask>.5).astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]
    return field/max(1,float(field.max()))
def paint(rgb,mask,layer):
    op=layer.get('surface',{})
    hue=op.get('hue');mat=op.get('material')
    if not hue and not mat and not op.get('relief'):return rgb
    h,w=mask.shape
    if min(w,h)<2:return rgb
    src=rgb.astype('f');gray=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    pixels=mask>.45
    if not pixels.any():return rgb
    center=float(gray[pixels].mean())
    tone=gray-center
    chroma=src-gray[:,:,None]
    if op.get('relief'):
        # Flatten fine photographic texture and reshape the shading using the outline.
        base=cv.resize(gray,(min(w,65),min(h,65)),interpolation=cv.INTER_AREA)
        smooth=cv.resize(base,(w,h),interpolation=cv.INTER_CUBIC)
        grad=cv.GaussianBlur(gray,(0,0),1.7)-gray
        contour=np.maximum(0,grad-3)
        d=extent(mask)
        shade=(np.sqrt(d)-.42)*38
        shade+=np.clip(cv.Sobel(d,cv.CV_32F,1,0)+cv.Sobel(d,cv.CV_32F,0,1),-1,1)*16
        tone=.73*(smooth-center)+.19*tone+shade-.8*contour
        tone=18*np.round(tone/18)*.65+.35*tone
        chroma=cv.resize(cv.resize(chroma,(min(w,28),min(h,28)),interpolation=cv.INTER_AREA),(w,h),interpolation=cv.INTER_CUBIC)
    if mat:
        # Reconstruct a seeded field with the measured multiscale energy of the material.
        rng=np.random.default_rng(op['seed'])
        noise=np.zeros_like(gray)
        for size,gain in zip((2,5,12,28),mat['spectrum']):
            z=rng.normal(size=(max(2,h//size),max(2,w//size))).astype('f')
            noise+=gain*cv.resize(z,(w,h),interpolation=cv.INTER_CUBIC)
        levels=np.array(mat['levels'],'f')
        target=np.interp(gray,np.percentile(gray[pixels],[5,25,50,75,95]),levels).astype('f')
        tone=.59*tone+.41*(target-levels[2])+.68*noise
        if not hue:
            src=.48*chroma+.52*(np.array(mat['bgr'],'f')-center)+center+tone[:,:,None]
    if hue:
        goal=np.asarray(hue['bgr'],'f')
        residual=.14 if layer['kind']!='person' else .55
        src=goal+(.83*tone)[:,:,None]+residual*(chroma+center-goal)
    elif not mat:src=chroma+(tone+center)[:,:,None]
    return np.clip(src,0,255).astype('uint8')
