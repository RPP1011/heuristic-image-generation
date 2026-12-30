"""Train the caption associations and the masked background patch bank."""
from pathlib import Path
import io,zipfile,hashlib,base64,re,json,gzip,math
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,requests
from PIL import Image

cv2.setNumThreads(1)
CACHE=Path('cache')
SIZE=120
ANCHORS={k:v.split() for k,v in (line.split(':') for line in """beach:beach beaches shore coastline
ocean:ocean sea waves surf
lake:lake pond
river:river stream
waterfall:waterfall falls
mountain:mountain mountains hillside hills
snow:snow snowy ski slope skiing
forest:forest woods woodland jungle
trees:tree trees
grass:grass lawn grassy
field:field pasture meadow
park:park
garden:garden flowers flower
desert:desert dunes
rocks:rocks rocky stones
sky:sky clouds cloudy
sunset:sunset sunrise dusk
night:night nighttime dark evening
city:city skyline downtown skyscrapers urban
street:street streets intersection traffic
road:road highway
bridge:bridge overpass
building:building buildings architecture
house:house houses home
tower:tower towers steeple
station:station railway railroad tracks platform
airport:airport runway tarmac
harbor:harbor marina port dock docks pier
stadium:stadium ballpark baseball
court:court tennis
kitchen:kitchen kitchens
bathroom:bathroom bathrooms restroom
bedroom:bedroom bedrooms
living room:living lounge sofa couch
office:office desk computer
restaurant:restaurant cafe diner
store:store shop market
table:table tabletop counter
wall:wall walls brick
floor:floor carpet rug""".splitlines())}
IGNORE=set('a an of as it on in at to with near is are this there the and or by out for from these next that some other picture image photo one two three standing sitting looking large small very white black blue red green yellow brown pink purple orange gray'.split())

def collect():
    with zipfile.ZipFile('anno.zip') as z:
        captions=json.load(z.open('annotations/captions_train2017.json'))
        data=json.load(z.open('annotations/instances_train2017.json'))
    labels=defaultdict(Counter)
    for r in captions['annotations']:
        labels[r['image_id']].update(sorted(set(re.findall('[a-z]+',r['caption'].lower()))-IGNORE))
    del captions
    by=defaultdict(list)
    for r in data['annotations']:by[r['image_id']].append(r)
    freq=Counter()
    tagged=defaultdict(Counter)
    candidates=defaultdict(list)
    for im in data['images']:
        i=im['id'];words=labels[i]
        freq.update(words.keys())
        for name,vocab in ANCHORS.items():
            n=sum(words[w] for w in vocab)
            if n<2:continue
            tagged[name].update(words.keys())
            tagged[name]['#']+=1
            if im['license']!=4:continue
            rows=by[i]
            if any(r['iscrowd'] for r in rows):continue
            # Prefer wide, unobstructed settings. Occluding objects are removed below.
            area=sum(r['area'] for r in rows)/(im['width']*im['height'])
            priority=min(5,n)-7*area-.55*abs(math.log(im['width']/im['height']))
            candidates[name].append((priority,i,im,rows))
    vocab={}
    for k,words in tagged.items():
        associations={}
        for w,n in words.items():
            if w=='#' or n<6:continue
            lift=math.log((n+1)/(words['#']+2)*len(labels)/(freq[w]+2))
            if lift>.5:associations[w]=round(lift*n/(n+12),4)
        vocab[k]=dict(n=words['#'],tokens=dict(sorted(associations.items(),key=lambda p:-p[1])[:200]))
    used=set();todo={}
    for k,rows in sorted(candidates.items(),key=lambda pair:len(pair[1])):
        todo[k]=[]
        for _,i,im,ann in sorted(rows,reverse=True):
            if i in used:continue
            used.add(i)
            todo[k].append((im,ann))
            if len(todo[k])==11:break
    return vocab,todo

def fetch(pair):
    im,rows=pair
    code=im['flickr_url'].split('/')[-1].split('_')[0]
    meta=CACHE/(code+'.json')
    f=CACHE/im['file_name']
    try:
        if not meta.exists():
            r=requests.get('https://www.flickr.com/services/oembed/',params=dict(url='https://www.flickr.com/photos/anyone/'+code+'/',format='json'),timeout=12)
            r.raise_for_status();meta.write_bytes(r.content)
        obj=json.loads(meta.read_bytes())
        if not obj.get('author_name'):return
        if not f.exists():
            r=requests.get('https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/'+f.name,timeout=20)
            r.raise_for_status();f.write_bytes(r.content)
        raw=f.read_bytes()
        pic=np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
        src=dict(image=im['id'],author=obj['author_name'],title=obj['title'],
                 url=obj['author_url'].rstrip('/')+'/'+code+'/',sha256=hashlib.sha256(raw).hexdigest(),
                 license='https://creativecommons.org/licenses/by/2.0/')
        mask=np.zeros(pic.shape[:2],'B')
        for r in rows:
            for pts in r['segmentation']:
                cv2.fillPoly(mask,[np.rint(np.reshape(pts,(-1,2))).astype('i')],255)
        mask=cv2.resize(mask,(SIZE,SIZE),interpolation=cv2.INTER_AREA)
        mask=cv2.dilate((mask>0).astype('B'),np.ones((5,5),'B'))
        if mask.mean()>.72:return
        src['masked']=round(float(mask.mean()),5)
        frame=cv2.resize(pic,(SIZE,SIZE),interpolation=cv2.INTER_AREA)
        frame=cv2.inpaint(frame,mask,4,cv2.INPAINT_TELEA)
        pal=Image.fromarray(frame).quantize(colors=128,dither=Image.Dither.NONE)
        b64=lambda b:base64.b64encode(b).decode()
        return dict(source=src,palette=b64(bytes(pal.getpalette())),index=b64(pal.tobytes()))
    except (requests.RequestException,ValueError,OSError,KeyError):return

def main():
    CACHE.mkdir(exist_ok=True)
    cues,tasks=collect()
    print('candidates',sum(map(len,tasks.values())))
    data={}
    with ThreadPoolExecutor(9) as pool:
        jobs={k:[pool.submit(fetch,r) for r in rows] for k,rows in tasks.items()}
        for k in sorted(jobs):
            items=[j.result() for j in jobs[k] if j.result()]
            print(k,len(items),flush=True)
            if len(items)>=4:data[k]=dict(**cues[k],examples=items[:4])
    assert len(data)>=28
    raw=gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0)
    d=Path('plates');d.mkdir(exist_ok=True)
    for i,j in enumerate(range(0,len(raw),435000)):
        (d/f'p{i:02d}.chunk').write_bytes(raw[j:j+435000])
    Path('sources.json').write_text(json.dumps({k:[u['source'] for u in v['examples']] for k,v in data.items()},indent=1)+'\n')
    print('DONE',len(data),len(raw))
if __name__=='__main__':main()
