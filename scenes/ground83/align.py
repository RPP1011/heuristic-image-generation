"""Learn region identity and source ownership using only annotations from the training split."""
import json,zipfile,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import cv2 as cv

def save(name,x):Path(name+'.json').write_text(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n')
def read(name):return json.loads(Path(name+'.json').read_text())
def get(filename,file,digest):
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest
    with zipfile.ZipFile(filename) as z:return json.load(z.open(file))
def raster(s,b,n=48):
    x,y,w,h=b
    mask=np.zeros((n,n),'uint8')
    for poly in s:
        xy=(np.array(poly).reshape(-1,2)-[x,y])*[n/w,n/h]
        cv.fillPoly(mask,[np.floor(xy).astype('i')],1)
    return mask
def associate(item,others):
    x,y,w,h=item['bbox']
    best=0;target=None;mask=None
    for q in others:
        a,b,c,d=q['bbox']
        area=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
        if area<.45*max(w*h,c*d):continue
        if mask is None:mask=raster(item['segmentation'],[x-w*.5,y-h*.5,2*w,2*h])
        t=raster(q['segmentation'],[x-w*.5,y-h*.5,2*w,2*h])
        score=cv.countNonZero(mask&t)/max(1,cv.countNonZero(mask|t))
        if score>best:best=score;target=q['label']
    return target if best>=.65 else None

def run():
    ann=get('anno.zip','annotations/instances_train2017.json','113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268')
    labels={i['id']:i['name'] for i in ann['categories']}
    corpus=defaultdict(list)
    for q in ann['annotations']:
        if q['iscrowd'] or min(q['bbox'][2:])<3:continue
        q['label']=labels[q['category_id']]
        corpus[q['image_id']].append(q)
    print('COCO',len(corpus),flush=True)
    lvis=get('lvis.zip','lvis_v1_train.json','334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba')
    names=read('names')
    print('LVIS',len(lvis['annotations']),flush=True)
    votes=defaultdict(lambda:[Counter(),Counter()])
    known={q['id'] for q in ann['images']}
    assert not {r['image_id'] for r in lvis['annotations']}-known
    for i,r in enumerate(lvis['annotations']):
        c=str(r['category_id'])
        if c not in names or min(r['bbox'][2:])<3:continue
        k=r['image_id']
        target=associate(r,corpus[k])
        votes[c][int(k%5==0)][target or '-']+=1
    links={}
    for c in sorted(names):
        a,b=votes[c]
        top=[(t,n) for t,n in a.most_common() if t!='-']
        if not top:continue
        t,n=top[0];m=sum(a.values())
        if n>=6 and n/m>=.55:
            links['region'+c]=dict(names=names[c],target=t,train=[n,m],held=[b[t],sum(b.values())])
    save('links',links)
    print('LINKS',len(links),[(r['names'][0],r['target']) for r in links.values()],flush=True)
if __name__=='__main__':run()
