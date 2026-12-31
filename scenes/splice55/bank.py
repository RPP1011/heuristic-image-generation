"""Fit a bank of segmented appearance samples and data-driven pair affinities."""
from catalog import polygon
from press import strokes
from acquire import filename
from plan import read,sha,save
from mathops import *
from scipy.ndimage import distance_transform_edt
from pathlib import Path
from itertools import combinations
import io,json,zipfile

N=192
def pack(a):
    x,y,w,h=a['bbox']
    meta=strokes(a)
    photo=cv.imread(str(filename(a['image_id'])),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    mask=polygon(a,N)
    T=np.array([[(N-5)/w,0,2-(N-5)*x/w],[0,(N-5)/h,2-(N-5)*y/h]])
    rgb=cv.warpAffine(photo,T,(N,N),borderMode=cv.BORDER_REPLICATE)
    if meta['flip']:mask=mask[:,::-1].copy();rgb=rgb[:,::-1].copy()
    # Extend only the nearest interior color into the padding needed for registration.
    iy,ix=distance_transform_edt(mask==0,return_distances=False,return_indices=True)
    raw=rgb[iy,ix]
    record=dict(id=a['id'],image=a['image_id'],quality=meta['quality'],ratio=w/h)
    wgt=np.mean(raw[mask>0],axis=0)
    return (record,mask,wgt,cv.imencode('.webp',raw,[cv.IMWRITE_WEBP_QUALITY,91])[1].tobytes(),
            cv.imencode('.png',mask,[cv.IMWRITE_PNG_COMPRESSION,8])[1].tobytes())

def pairs(samples):
    out=[]
    for (a,m,c,*_),(b,n,d,*_) in combinations(samples,2):
        assert a['image']!=b['image']
        r=abs(np.log(a['ratio']/b['ratio']))
        tint=np.linalg.norm(c-d)/150
        for flip in (False,True):
            second=n[:,::-1] if flip else n
            overlap=np.sum(m&second)/np.sum(m|second)
            aff=3.6*overlap-1.2*r-.42*tint+.58*(a['quality']+b['quality'])
            out.append([a['id'],b['id'],flip,round(float(aff),6)])
    return sorted(out,key=lambda x:-x[3])
def main():
    groups=read('groups')
    db={}
    for r in read('sources'):assert sha(filename(r['image']).read_bytes())==r['sha256']
    with zipfile.ZipFile('atlas.zip','w') as z:
        def put(f,d):z.writestr(zipfile.ZipInfo(f,date_time=(2020,1,1,0,0,0)),d)
        for name,views in read('selected').items():
            rows={a['id']:a for g in groups[name] for a in g['rows']}
            db[name]=[]
            for view in views:
                samples=[pack(rows[k]) for k in view]
                for s,_,_,texture,mask in samples:
                    put(str(s['id'])+'.webp',texture)
                    put(str(s['id'])+'.png',mask)
                db[name].append(dict(samples={str(a[0]['id']):a[0] for a in samples},pairs=pairs(samples)))
        put('bank.json',json.dumps(db,separators=(',',':'),sort_keys=True).encode())
    print(sum(len(v) for v in db.values()),Path('atlas.zip').stat().st_size,sha(Path('atlas.zip').read_bytes()))
    print('BANK')
if __name__=='__main__':main()
