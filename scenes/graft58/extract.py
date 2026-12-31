"""Build a deterministic pool of photo regions. No validation caption is read here."""
from plan import *
from acquire import fetch,filename
from catalog import polygon
from motif import ALIASES, COLORS
from mathops import *
from scipy.ndimage import distance_transform_edt
from bank import pairs
import sys

URL='https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip'
def load_regions():
    z=Path('lvis.zip')
    if not z.exists():
        import urllib.request
        urllib.request.urlretrieve(URL,z)
    assert sha(z.read_bytes())=='334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba'
    with zipfile.ZipFile(z) as handle:
        data=json.load(handle.open('lvis_v1_train.json'))
    labels={a['id']:a for a in data['categories']}
    bank={r['image']:r for r in read('../motif/bank')}
    excluded=set(read('selected'))|set(COLORS)|set('man woman people child girl boy baby'.split())
    excluded.update(t for a in ALIASES.values() for t in a.split())
    def name(t):return re.sub(r' *\(.*?\)','',t.replace('_',' ')).lower().strip()
    classes={i:sorted({name(v) for v in a['synonyms'] if re.fullmatch('[a-z][a-z -]{1,42}',name(v))}) for i,a in labels.items()}
    classes={i:v for i,v in classes.items() if v and not excluded.intersection(v)}
    candidates=defaultdict(dict)
    support=defaultdict(set)
    for a in data['annotations']:
        i=a['image_id'];c=a['category_id']
        if c not in classes:continue
        support[c].add(i)
        if i not in bank:continue
        x,y,w,h=a['bbox'];W,H=bank[i]['size']
        if min(w,h)<19 or max(w,h)<50 or a['area']<900 or a['area']/(w*h)<.12:continue
        edge=sum([x<2,y<2,x+w>W-2,y+h>H-2])
        merit=(a['area']**.5)*(.29**edge)
        cur=candidates[c].get(i)
        if cur is None or cur[0]<merit:candidates[c][i]=(merit,a)
    pools={c:sorted(v.values(),key=lambda s:(-s[0],s[1]['id']))[:9] for c,v in candidates.items() if len(v)>=2}
    print(len(pools),'region types',flush=True)
    return classes,pools,support,bank

def discover(pools,bank):
    good={}
    for j in [0,3,6]:
        wanted={a['image_id'] for c,g in pools.items() if sum(r['image_id'] in good for _,r in g)<(3 if j==0 else 2) for _,a in g[j:j+3]}
        good.update(fetch([bank[i] for i in sorted(wanted-set(good))]))
    use={}
    for c,g in sorted(pools.items()):
        chosen=[a for _,a in g if a['image_id'] in good][:3]
        if len(chosen)>=2:use[c]=[a['id'] for a in chosen]
    ids=sorted({a['image_id'] for c in use for _,a in pools[c] if a['id'] in use[c]})
    save('choices',use)
    save('extra_sources',[good[i] for i in ids])
    print('accepted',len(use),len(ids),flush=True)

def tile(a,score):
    n=192
    m=polygon(a,n);x,y,w,h=a['bbox']
    image=cv.imread(str(filename(a['image_id'])),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    transform=np.array([[(n-5)/w,0,2-(n-5)*x/w],[0,(n-5)/h,2-(n-5)*y/h]])
    crop=cv.warpAffine(image,transform,(n,n),borderMode=cv.BORDER_REPLICATE)
    iy,ix=distance_transform_edt(m==0,return_distances=False,return_indices=True)
    rec=dict(id=a['id']+100000000,image=a['image_id'],quality=round(float(score),6),ratio=w/h)
    return rec,m,np.mean(crop[m>0],axis=0),crop[iy,ix]

def main():
    classes,pools,support,bank=load_regions()
    if '--discover' in sys.argv:discover(pools,bank)
    else:fetch(read('extra_sources'),True)
    metadata=read('extra_sources')
    for r in metadata:assert sha(filename(r['image']).read_bytes())==r['sha256']
    choices=read('choices');db={}
    save('membership',{c:sorted(support[int(c)]) for c in choices})
    save('names',{c:classes[int(c)] for c in choices})
    with zipfile.ZipFile('regions.zip','w') as z:
        def put(f,d):z.writestr(zipfile.ZipInfo(f,date_time=(2020,1,1,0,0,0)),d)
        for key,ids in choices.items():
            c=int(key)
            rows=[tile(a,t/pools[c][0][0]) for t,a in pools[c] if a['id'] in ids]
            assert len(rows)==len(ids)>=2
            for r,m,_,im in rows:
                put(str(r['id'])+'.webp',cv.imencode('.webp',im,[cv.IMWRITE_WEBP_QUALITY,84])[1].tobytes())
                put(str(r['id'])+'.png',cv.imencode('.png',m,[cv.IMWRITE_PNG_COMPRESSION,8])[1].tobytes())
            db['region'+key]=[dict(samples={str(r['id']):r for r,*_ in rows},pairs=pairs(rows))]
        put('bank.json',json.dumps(db,separators=(',',':'),sort_keys=True).encode())
    print(len(db),Path('regions.zip').stat().st_size,sha(Path('regions.zip').read_bytes()),'REGIONS')
if __name__=='__main__':main()
