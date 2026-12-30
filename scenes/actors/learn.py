"""Fit a sparse pose atlas to licensed COCO train2017 people. No validation input."""
import json,sys,zipfile,re,hashlib,base64,io,gzip,math
from collections import defaultdict,Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
sys.path[:0]=['../forms','..']
from fit import ROOT,download
from credits import credit

def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
GROUPS=[
 ('seat',r'sitting|sits|sit|seated|bench|chair|sofa|couch',28),
 ('ride',r'riding|rides|horse|bicycle|bike|motorcycle|cycling|cyclist',18),
 ('board',r'skateboarder|skateboard|skateboarding|snowboarding|snowboard|skier|skis|skiing',18),
 ('sport',r'tennis|baseball|soccer|frisbee|batting|racket',14),
 ('carry',r'holding|carrying|umbrella|laptop|phone|reading|book|talking',22),
 ('stand',r'walking|standing|crossing|looking|waiting',20)]
def candidates():
    with zipfile.ZipFile('anno.zip') as z:
        people=json.loads(z.read('annotations/person_keypoints_train2017.json'))
        caps=defaultdict(list)
        for s in json.loads(z.read('annotations/captions_train2017.json'))['annotations']:
            caps[s['image_id']].append(norm(s['caption']))
    images={im['id']:im for im in people['images'] if im['license'] in [4,5]}
    groups=defaultdict(list)
    for r in people['annotations']:
        im=images.get(r['image_id'])
        if im is None or r['iscrowd'] or not isinstance(r['segmentation'],list):continue
        x,y,w,h=r['bbox']
        if min(x,y,im['width']-x-w,im['height']-y-h)<1 or h<90 or w<30:continue
        if not .18<w/h<1.65 or r['area']<3000:continue
        q=np.asarray(r['keypoints']).reshape(17,3)[[0,*range(5,17)]]
        vis=q[:,2]
        if vis.min()<1 or (vis==2).sum()<9:continue
        pts=q[:,:2].astype(float)
        hip=pts[7:9].mean(0)
        torso=np.linalg.norm(hip-pts[1:3].mean(0))
        if torso<26 or not 1.65<h/torso<6:continue
        words=' '.join(caps[im['id']])
        if not re.search(r'\b(man|woman|men|women|lady|gentleman|guy|adult)\b',words):continue
        if re.search(r'\b(baby|kid|child|girl|boy|children|teen|boys|girls|kids|shirtless|bathing|naked|topless|swimsuit|beach|swim|bikini|underwear|surfing|surfer|pool|bare|trunks|nude|barefoot)\b',words):continue
        group=next((k for k,pat,_ in GROUPS if re.search(r'\b('+pat+r')\b',words)),None)
        if group is None:continue
        z=(pts-hip)/torso
        # Mirror to a common convention only when clustering. Keep the raw crop.
        d=z.copy()
        if d[0,0]<0:d[:,0]*=-1
        rank=np.log(h)+.12*(vis==2).sum()+.7*min(.6,r['area']/(w*h))
        groups[group].append(dict(im=im,ann=r,z=z,hip=hip,torso=torso,rank=rank,desc=d.reshape(-1)))
    selected=[]
    seen=set()
    for k,_,n in GROUPS:
        pool=sorted(groups[k],key=lambda t:(-t['rank'],t['ann']['id']))
        pool=pool[:max(3*n,round(.65*len(pool)))]
        print(k,len(groups[k]),len(pool),flush=True)
        if not pool:continue
        D=np.array([r['desc'] for r in pool])
        score=np.array([r['rank'] for r in pool])
        dist=np.zeros(len(pool))+3
        for _ in range(n):
            order=np.argsort(-(np.minimum(2.5,dist)+.8*score),kind='stable')
            j=next((j for j in order if pool[j]['im']['id'] not in seen),None)
            if j is None:break
            r=pool[j];seen.add(r['im']['id'])
            dist=np.minimum(dist,np.linalg.norm(D-D[j],axis=1))
            selected.append((k,r))
    return selected

def encode(item):
    k,r=item
    im=r['im'];f=ROOT/im['file_name']
    if not download(r):raise OSError(str(f))
    key='actor'+str(r['ann']['id'])
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    ref=dict(image=im['file_name'],image_id=im['id'],license=im['license'],source=im['flickr_url'],sha256=sha)
    W,H=im['width'],im['height']
    mask=np.zeros((H,W),np.uint8)
    for poly in r['ann']['segmentation']:
        cv2.fillPoly(mask,[np.asarray(poly).reshape(-1,2).round().astype('int32')],255)
    x,y,w,h=cv2.boundingRect(mask)
    crop=cv2.imread(str(f))[y:y+h,x:x+w,::-1]
    alpha=mask[y:y+h,x:x+w].astype('f')/255
    scale=min(1,192/max(w,h))
    size=(round(w*scale),round(h*scale))
    a=cv2.resize(alpha,size,interpolation=cv2.INTER_AREA)
    rgb=cv2.resize(crop*alpha[:,:,None],size,interpolation=cv2.INTER_AREA)/np.maximum(a[:,:,None],.01)
    # Quantized appearance basis, separate from the 13 joint control points.
    layer=np.zeros((size[1],size[0],4),np.uint8)
    layer[:,:,:3]=np.clip(np.rint(rgb/8)*8,0,255)
    layer[:,:,3]=np.rint(a*255)
    buf=io.BytesIO()
    Image.fromarray(layer).save(buf,'WEBP',quality=84,method=5)
    return dict(id=key,group=k,joints=r['z'].round(5).tolist(),
                box=((np.array([x,y,w,h])-[*r['hip'],0,0])/r['torso']).round(5).tolist(),
                tile=base64.b64encode(buf.getvalue()).decode()),ref
def main():
    src=candidates()
    with ThreadPoolExecutor(8) as pool:
        data=list(pool.map(encode,src))
    rows=[r for r,c in data]
    refs={r['id']:c for r,c in data}
    saved=Path('actor_credits.json')
    if saved.exists():
        manifest=json.loads(saved.read_text())
        assert all(k in refs and v['sha256']==refs[k]['sha256'] for k,v in manifest.items())
        refs=manifest
    else:
        with ThreadPoolExecutor(6) as pool:
            refs=dict(pool.map(credit,refs.items()))
    refs={k:r for k,r in refs.items() if r.get('author') and r.get('url')}
    rows=[r for r in rows if r['id'] in refs]
    if not rows:raise ValueError('No usable keypoints')
    info={r['id']:{k:v for k,v in r.items() if k!='tile'} for r in rows}
    Path('actor_credits.json').write_text(json.dumps(refs,indent=2)+'\n')
    Path('anchors.json').write_text(json.dumps(info,indent=1)+'\n')
    raw=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
    dest=Path('checkpoint');dest.mkdir(exist_ok=True)
    for path in dest.glob('m[0-9][0-9].chunk'):path.unlink()
    for j,x in enumerate(range(0,len(raw),490000)):
        (dest/f'm{j:02d}.chunk').write_bytes(raw[x:x+490000])
    print(len(rows),len(raw),hashlib.sha256(raw).hexdigest(),Counter(t['group'] for t in rows))
    print('attributed',sum('author' in r for r in refs.values()))
    page=Image.new('RGB',(960,110*((len(rows)+9)//10)),'#e5e7e6')
    for i,r in enumerate(rows):
        t=Image.open(io.BytesIO(base64.b64decode(r['tile']))).convert('RGBA')
        t.thumbnail((94,106));page.paste(t,(96*(i%10)+(96-t.width)//2,110*(i//10)),t)
    page.save('atlas.jpg',quality=85)
if __name__=='__main__':main()
