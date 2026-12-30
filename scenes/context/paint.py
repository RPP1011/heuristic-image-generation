"""Multi-source scenery, silhouette placement, ambient transfer and contact shadows."""
from collections import defaultdict
import numpy as np

from common import cv
from generate import layout, tint, blur, resize
from bank import BANK

S = 512


def image(record):
    a = cv.imread(str(BANK/record['image']))
    if a is None:
        raise FileNotFoundError(record['image'])
    return a


def alpha(shape, objects):
    m = np.zeros(shape[:2], 'uint8')
    for o in objects:
        for poly in o['polys']:
            pts = np.rint(np.reshape(poly, (-1,2))*16).astype('i')
            cv.fillPoly(m, [pts], 255, shift=4)
    return m


def context(r, names, rng):
    """Remove matching subjects before sampling a square background window."""
    im = image(r)
    h,w = im.shape[:2]
    hole = alpha(im.shape, [o for o in r['objects'] if o['name'] in names or o['area']>.008])
    side = min(w,h)
    left,top = rng.integers(0,w-side+1), rng.integers(0,h-side+1)
    sl = np.s_[top:top+side,left:left+side]
    im = resize(im[sl], (S,S))
    hole = cv.dilate(resize(hole[sl], (S,S)), np.ones((11,11), 'uint8'))
    if hole.any() and not hole.all():
        cost = cv.resize(im,(192,192),interpolation=cv.INTER_AREA)
        missing = resize(hole,(192,192))
        fill = cv.inpaint(cost, missing, 4, cv.INPAINT_TELEA)
        w = blur(hole.astype('f')/255, 4)[:,:,None]
        im = im + w*(resize(fill,(S,S)).astype('f') - im)
    return im.astype('f'), hole.astype('f')/255


def cut(top, bottom, y, upper_mask, lower_mask):
    """Dynamic program for a continuous seam near the intended horizon."""
    n = 128
    a,b = (resize(x,(n,n)) for x in (top,bottom))
    cost = blur(np.mean(np.abs(a-b),axis=2),1)
    cost += 520*((np.arange(n)[:,None]/n-y)**2)
    # Prefer a seam that leaves missing texture outside the retained strip.
    missing = resize(upper_mask-lower_mask,(n,n)).cumsum(0)
    cost += .65*missing
    trace = np.zeros((n,n),'i')
    for x in range(1,n):
        old = np.pad(cost[:,x-1],1,constant_values=1e9)
        choices = np.array([old[:-2]+3,old[1:-1],old[2:]+3])
        cost[:,x] += choices.min(0)
        trace[:,x] = choices.argmin(0)-1
    path = np.zeros(n,'i')
    path[-1] = cost[:,-1].argmin()
    for x in range(n-1,0,-1):
        path[x-1] = path[x]+trace[path[x],x]
    path = np.clip(path/n, y-.12, y+.12)
    line = np.interp(np.arange(S)/S, np.arange(n)/n, path)
    return (np.arange(S)[:,None]/S < line).astype('f')


def pyramid_join(a,b,w):
    out = np.zeros_like(a)
    for level in range(6):
        lows = [cv.pyrDown(x) for x in (a,b,w)]
        u,v = [x-cv.pyrUp(low) for x,low in zip((a,b),lows)]
        z = blur(w, 1.3)[:,:,None]
        out += resize(u*z+v*(1-z),(S,S))
        a,b,w = lows
    return out + resize(a*w[:,:,None] + b*(1-w[:,:,None]), (S,S))


def scenery(records, p, rng):
    views = [context(records[i],p['boxes'],rng) for i in p['backgrounds']]
    (main,m),(high,h),(low,l) = views
    for field in (high,low):
        field += np.clip(main.mean((0,1))-field.mean((0,1)), -48, 48)*.62
    a = cut(high,main,.26,h,m)
    b = cut(main,low,.76,m,l)
    composite = pyramid_join(high,main,a)
    composite = pyramid_join(composite,low,b)
    # A shallow depth of field reduces unwanted background detail.
    focus = blur(composite, 2.4)
    softer = blur(resize(composite,(128,128)),1.3)
    z = np.clip(np.abs(np.arange(S,dtype='f')/S-.66)*1.8,0,1)[:,None,None]
    coverage = [float((b-a).mean()), float(a.mean()), float(1-b.mean())]
    return resize(focus*(1-z)+resize(softer,(S,S))*z,(1024,1024)),coverage


def extract(record, members, colors):
    photo = image(record)
    entries = [record['objects'][i] for i in members]
    mask = alpha(photo.shape, entries)
    for o in entries:
        request = colors[o['name']].pop(0)
        if request:
            area = alpha(photo.shape,[o]) > 0
            base = photo.astype('f')
            recolored = tint(base, area, request)
            lum = cv.cvtColor(base,cv.COLOR_BGR2GRAY)
            q = np.percentile(lum[area], [6, 92])
            shade = np.clip((lum-q[0])/max(1.,q[1]-q[0]), 0, 1)
            strength = .12 + .88*np.minimum(1.,shade*3.5)
            photo[area] = (recolored*strength[:,:,None])[area]
    x,y,w,h = cv.boundingRect(mask)
    box = np.s_[y:y+h,x:x+w]
    m = mask[box]
    inner = cv.erode(m,np.ones((3,3),'uint8'))
    if inner.sum() < m.sum()*.65:
        inner = m
    _, idx = cv.distanceTransformWithLabels(255-inner,cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    tex = photo[box][inner>0][idx-1]
    return tex, m


def render(records, plan, studio=False, synth=None):
    rng = np.random.default_rng(plan['seed'])
    scene = plan['scene']
    colors = defaultdict(list)
    for obj in scene['objects']:
        colors[obj['name']].append(obj['color'])
    if studio:
        canvas, fractions = np.full((1024,1024,3),219,'f'), []
    else:
        canvas, fractions = scenery(records,plan,rng)
    traces = []
    cells = layout(scene)
    learned = plan['placement']
    order = [learned['support'],1-learned['support']] if learned else range(len(plan['foreground']))
    for j in order:
        layer = plan['foreground'][j]
        record = records[layer['source']]
        tex,mask = extract(record,layer['members'],colors)
        ratio = tex.shape[1]/tex.shape[0]
        if learned:
            cx,cy = .5,.61
            cw = ch = .72 if not traces else .72*learned['size']
        elif len(plan['foreground']) == 1:
            stats = np.array(list(plan['boxes'].values()))
            xy = np.mean(stats[:,:2],axis=0)
            cx = np.clip(.5+(xy[0]-.5)*.48, .425,.575)
            cy = np.clip(xy[1], .38,.675)
            size = np.clip(.50+.60*stats[:,2:].max(), .56,.82)
            cw,ch = size,size
        else:
            cx,cy,cw,ch = cells[j]
        width,height = round(1024*min(cw,ch*ratio)),round(1024*min(ch,cw/ratio))
        x = int(np.clip(cx*1024-width/2,16,1008-width))
        y = int(np.clip(cy*1024-height/2,16,1008-height))
        if learned and traces:
            u,v,w,h = traces[0]['box']
            x = int(np.clip(u+(.5+learned['relative_x'])*w-width/2,16,1008-width))
            y = int(np.clip(v+learned['relative_y']*h-height,16,1008-height))
        elif not learned and len(plan['foreground']) > 1 and not scene['direction'] in ('above','below') and len(cells)<4:
            y = round(.755*1024)-height
        sl = np.s_[y:y+height,x:x+width]
        mask = blur(resize(mask,(width,height)).astype('f')/255.,1.35)
        material = cv.resize(tex,(width,height),interpolation=cv.INTER_CUBIC).astype('f')
        if synth is not None:
            items = [record['objects'][i] for i in layer['members']]
            material = synth(material, mask, items)
        near = canvas[sl].mean((0,1))
        if not studio:
            # Weak reflected environmental light. Preserve requested hues.
            material *= np.clip(1+.24*(near-near.mean())/160, .86,1.14)
            material += np.clip((near.mean()-material[mask>.4].mean())*.14,-14,14)
        # Compress a reflected alpha mask onto the support plane.
        if (cy > .5 or y+height>685) and scene['direction'] not in ('above','below'):
            shadow = np.zeros((256,256),'f')
            w = max(width//4,2)
            h = max(height//28,3)
            xp = x//4
            yp = min((y+height)//4-h//2,256-h)
            shadow[yp:yp+h,xp:xp+w] = resize(mask[::-1],(w,h))
            fog = .40*blur(shadow,3.8)+.25*blur(shadow,10)
            canvas *= 1-resize(fog,(1024,1024))[:,:,None]
        canvas[sl] += mask[:,:,None]*(material-canvas[sl])
        traces.append(dict(layer=j,box=[x,y,width,height], fraction=float(mask.sum()/1024**2)))
    return np.clip(canvas,0,255).astype('uint8'),dict(layers=traces, background=fractions)


if __name__ == '__main__':
    import json
    records = json.load(open('training.json'))
    plans = json.load(open('dev.json'))
    imgs = [cv.resize(render(records,p)[0],(252,252),interpolation=cv.INTER_AREA)
            for p in plans.values() if 'error' not in p]
    cv.imwrite('dev.jpg', np.vstack([np.hstack(imgs[:4]),np.hstack(imgs[4:])]))
