"""Fit a ground-plane prior from repeated instances and lighting profiles from train photographs."""
import numpy as np
import sys,json,zipfile,re,hashlib,random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import defaultdict
from PIL import Image
sys.path[:0]=['../forms','..']
from fit import ROOT,download

def geometry(z):
    data=json.loads(z.read('annotations/instances_train2017.json'))
    categories={x['id']:x['name'] for x in data['categories']}
    sizes={r['id']:(r['width'],r['height']) for r in data['images']}
    groups=defaultdict(list)
    for a in data['annotations']:
        im=a['image_id'];w,h=sizes[im]
        x,y,b,c=a['bbox']
        if a['iscrowd'] or min(x,y,w-x-b,h-y-c)<2 or c/h<.08 or b/w<.04:continue
        groups[im,categories[a['category_id']]].append((c/h,(y+c)/h))
    samples=defaultdict(list)
    for (im,name),rows in sorted(groups.items()):
        if len(rows)<2:continue
        (a,u),(b,v)=min(rows),max(rows)
        if b-a<.055 or b/a<1.27 or v<=u:continue
        slope=(v-u)/(b-a);horizon=u-a*slope
        if .08<slope<4 and .1<horizon<.85:samples[name].append([slope,horizon])
    bank={}
    for name,rows in sorted(samples.items()):
        if len(rows)<8:continue
        s,h=np.median(rows,0)
        bank[name]=dict(n=len(rows),slope=round(float(s),5),horizon=round(float(h),5))
    return bank

def candidates(z):
    data=json.loads(z.read('annotations/captions_train2017.json'))
    words=defaultdict(list)
    for x in data['annotations']:words[x['image_id']].append(x['caption'].lower())
    patterns={'dusk':'sunset|sunrise|dusk|dawn|twilight','night':'night|nighttime|nightfall|midnight',
              'cloud':'overcast|cloudy|rainy|foggy|misty','day':'sunny|daylight|sunlight|sunshine|daytime'}
    by=defaultdict(list)
    for im in data['images']:
        if im['license'] not in (4,5):continue
        text=words[im['id']]
        for name,expr in patterns.items():
            score=sum(bool(re.search(r'\b('+expr+r')\b',s)) for s in text)
            if score:
                by[name].append((score,im['id']));break
    rng=random.Random(7216)
    for k in patterns:
        rows=sorted(by[k]);rng.shuffle(rows);rows.sort(key=lambda r:-r[0])
        for _,i in rows[:128]:yield (k,i)

def measure(row):
    name,i=row
    f=f'{i:012d}.jpg'
    if not download(dict(im=dict(file_name=f))):return None
    path=ROOT/f
    with Image.open(path) as im:
        x=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BOX),float)
    y=x@np.array([.2126,.7152,.0722])
    stats=[*np.percentile(y,[10,50,90]),*x[:39].mean((0,1)),*x[86:].mean((0,1))]
    # Mean absolute luminance changes at three spatial scales.
    for k in (1,4,16):stats.append(np.abs(y[86:,k:]-y[86:,:-k]).mean())
    return [name,i,hashlib.sha256(path.read_bytes()).hexdigest(),[round(float(a),4) for a in stats]]

def main():
    with zipfile.ZipFile('anno.zip') as z:
        model=geometry(z);selected=list(candidates(z))
    with ThreadPoolExecutor(9) as pool:rows=list(filter(None,pool.map(measure,selected)))
    src=Path('statistics.json')
    if src.exists():
        old=json.loads(src.read_text())
        now={r[1]:r for r in rows}
        assert all(now[i][2:]==[sha,x] for name,i,sha,x in old)
        rows=old
    src.write_text(json.dumps(rows,separators=(',',':'))+'\n')
    profiles={}
    for k in ['day','cloud','night','dusk']:
        vectors=[r[-1] for r in rows if r[0]==k]
        assert len(vectors)>=24
        med=np.median(vectors,axis=0).round(4).tolist()
        profiles[k]=dict(n=len(vectors),luma=med[:3],upper=med[3:6],lower=med[6:9],detail=med[9:])
    print(len(model),'priors',len(rows),'of',len(selected),profiles)
    Path('world_model.json').write_text(json.dumps(dict(planes=model,light=profiles),indent=2)+'\n')
if __name__=='__main__':main()
