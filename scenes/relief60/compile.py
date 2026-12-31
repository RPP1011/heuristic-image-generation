"""Fit vector primitives. This is the only step that needs the original appearance banks."""
from graft import Banks
from splice import Atlas
from motif import model
from plan import read,sha
from mathops import *
import json,zipfile,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def traces(mask,epsilon,minimum):
    found,_=cv.findContours(mask.astype('uint8'),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
    contours=[]
    for c in found:
        if cv.contourArea(c)<minimum:continue
        points=cv.approxPolyDP(c,epsilon,True).reshape(-1,2)
        if len(points)>2:contours.append(points.ravel().tolist())
    return contours

def trace(args):
    atlas,k=args
    x,m=atlas.get(k)
    m=m>0
    shape=traces(m,1.05,9)
    if not shape:shape=traces(m,.35,0)
    assert shape,k
    smooth=blur(x,1.85)
    v=gray(smooth)
    interior=smooth[m]
    # Six ordered tonal bands with a separate BGR palette, no spatial RGB samples.
    levels=np.percentile(v[m],[10,27,50,73,90])
    code=np.searchsorted(levels,v[m])
    colors=[rgbbyte(np.mean(interior[code==i],0) if np.any(code==i) else np.mean(interior,0)).tolist() for i in range(6)]
    support=cv.dilate(m.astype('uint8'),np.ones((9,9),'uint8'))>0
    marks=[]
    for level in levels:
        keep=(v>level)&support
        marks.append(traces(keep,1.5,28))
    # Record residual power at two spatial scales. Never retain residual samples.
    hi=gray(x)-v
    mid=v-gray(blur(x,5.5))
    rms=lambda z:round(float(np.sqrt(np.mean(z[m]**2))),3)
    return k,dict(outline=shape,marks=marks,palette=colors,
                  clay=rgbbyte(interior.mean(0)).tolist(),rms=[rms(hi),rms(mid)])

def main():
    atlas=Banks(Atlas(),Atlas('regions.zip'))
    db=model()
    for views in db['classes'].values():
        for mode in views:
            for key in list(mode):
                if key not in ['terms','mass','coeff']:del mode[key]
    ids=set()
    for name,views in atlas.db.items():
        if name.startswith('region'):
            db['classes'][name]=[dict(mass=1,terms={},coeff=[[0,0,0]]*4)]
            db['geometry'][name]=[None,[.5,.5,.5,.5]]
        for view in views:
            for k,s in view['samples'].items():
                ids.add(int(k))
                view['samples'][k]=dict(image=s['image'],ratio=s['ratio'])
    with zipfile.ZipFile('vectors.zip','w') as z:
        def put(k,d):
            raw=json.dumps(d,separators=(',',':'),sort_keys=True).encode()
            z.writestr(zipfile.ZipInfo(str(k)+'.json',date_time=(2020,1,1,0,0,0)),raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
        put('planner',db);put('groups',atlas.db)
        sizes=[]
        with ThreadPoolExecutor(4) as pool:
            for i,(k,d) in enumerate(pool.map(trace,[(atlas,k) for k in sorted(ids)])):
                put(k,d)
                sizes.append(sum(len(x)//2 for band in [d['outline']]+d['marks'] for x in band))
                if i%500==0:print(i,flush=True)
    print(len(ids),len(atlas.db),np.percentile(sizes,[10,50,90]),Path('vectors.zip').stat().st_size,sha(Path('vectors.zip').read_bytes()),'COMPILED')
if __name__=='__main__':main()