"""Pair COCO skeletons and segmented objects. This stage never reads image pixels."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re,zipfile,random
import numpy as np
import cv2

lex=json.loads(Path('../relations/model.json').read_text())['lex']
nouns=re.compile(r'\b(?:'+ '|'.join(sorted(lex,key=len,reverse=True))+r')\b')
def norm(x):
    return ' '.join(re.findall('[a-z0-9]+',x.lower()))

def read(split):
    with zipfile.ZipFile('anno.zip') as z:
        def load(k):return json.loads(z.read('annotations/'+k+'_'+split+'2017.json'))
        captions=load('captions')['annotations']
        data=load('instances')
        names={x['id']:x['name'] for x in data['categories']}
        props=defaultdict(list)
        for r in data['annotations']:
            if r['iscrowd'] or r['category_id']==1 or r['area']<120: continue
            r['name']=names[r['category_id']]
            props[r['image_id']].append(r)
        del data
        people=defaultdict(list)
        for r in load('person_keypoints')['annotations']:
            if r['num_keypoints']>=8 and r['area']>=900:
                people[r['image_id']].append(r)
    return captions,props,people

def best(person,things,need_full):
    pts=np.array(person['keypoints']).reshape(17,3)[[0,*range(5,17)]]
    if need_full and min(pts[:,2])==0:return
    if not np.all(pts[[1,2,7,8],2]):return
    x=pts[:,:2].astype(float)
    shoulder=x[1:3].mean(0);hip=x[7:9].mean(0)
    s=np.linalg.norm(shoulder-hip)
    if s<13 or max(person['bbox'][2:])/s>6.3:return
    if need_full:
        lengths=np.linalg.norm(x[3:]-x[1:-2],axis=1)/s
        if lengths.max()>1.8:return
    ranked=[]
    for r in things:
        a,b,w,h=r['bbox']
        if min(w,h)<4 or max(w,h)>7*s:continue
        loc=(np.array([a+w/2,b+h/2])-hip)/s
        if np.linalg.norm(loc)>3.4:continue
        # Distances to the visible region in torso units, zero for an interior joint.
        polygons=[np.array(poly,np.float32).reshape(-1,2) for poly in r['segmentation']]
        d=[max(0.,-max(cv2.pointPolygonTest(p,tuple(x[j]),True) for p in polygons))/s
           if pts[j,2] else 9. for j in (5,6,11,12,7,8,0)]
        error=min(d)+.035*np.linalg.norm(loc)
        ranked.append((error,r,d,loc))
    if not ranked:return
    error,r,d,loc=min(ranked,key=lambda t:t[0])
    if min(d)>.7:return
    a,b,w,h=r['bbox']
    pose=(x-hip)/s
    # Pool left/right mirrored observations, exchanging anatomical indices.
    if loc[0]<0:
        loc[0]*=-1
        pose[:,0]*=-1
        pose=pose[[0,2,1,4,3,6,5,8,7,10,9,12,11]]
        d=[d[j] for j in (1,0,3,2,5,4,6)]
    return dict(pid=person['id'],oid=r['id'],name=r['name'],person=person['bbox'],prop=r['bbox'],
                joints=pose.round(4).tolist(),offset=loc.round(4).tolist(),dims=[round(w/s,4),round(h/s,4)],
                gap=np.round(d,4).tolist(),error=round(error,5))

def run(split):
    train=split=='train'
    captions,props,people=read(split)
    by=defaultdict(list)
    for r in captions:
        r['names']=[lex[x] for x in nouns.findall(norm(r['caption']))]
        by[r['image_id']].append(r)
    examples=[]
    for image,persons in sorted(people.items()):
        if not props[image]:continue
        for name in sorted(set(r['name'] for r in props[image])):
            relevant=[c for c in by[image] if name in c['names'] and 'person' in c['names']]
            if not relevant:continue
            targets=[r for r in props[image] if r['name']==name]
            pairs=[best(p,targets,train) for p in persons]
            pairs=[p for p in pairs if p]
            if not pairs:continue
            row=min(pairs,key=lambda p:p['error'])
            row.update(image=image,captions=[c['id'] for c in relevant])
            examples.append(row)
    print(split,len(examples),Counter(r['name'] for r in examples),flush=True)
    if train:
        Path('examples.json').write_text(json.dumps(examples))
        used={i for r in examples for i in r['captions']}
        Path('words.json').write_text(json.dumps({r['id']:norm(r['caption']) for r in captions if r['id'] in used}))
        return {norm(r['caption']) for r in captions}
    return captions,examples

def main():
    banned=run('train')
    captions,examples=run('val')
    images=set()
    for folder in ('views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:banned.add(norm(p['text']))
    rng=random.Random(615331)
    def accept(r):
        return r['image_id'] not in images and norm(r['caption']) not in banned
    def item(r):
        return dict(image=r['image_id'],caption_id=r['id'],text=r['caption'].strip(),seeds=[rng.randrange(2**31) for _ in range(2)])
    pool=sorted(captions,key=lambda r:r['id'])
    rng.shuffle(pool)
    out=[]
    def choose(r,p):
        images.add(r['image_id']);banned.add(norm(r['caption']))
        out.append(dict(**p,index=len(out)))
    # Draw the broad sample first so it is independent of the interaction filter.
    for r in pool:
        if accept(r):choose(r,dict(group='random',**item(r)))
        if len(out)==32:break
    matches={k:r for r in examples for k in r['captions']}
    validation=[];used=set()
    for r in pool:
        if not accept(r) or len(r['names'])!=2 or r['id'] not in matches:continue
        ex=matches[r['id']]
        if ex['image'] in used:continue
        used.add(ex['image'])
        validation.append(dict(group='interaction',**item(r),**{k:ex[k] for k in ('name','person','prop','pid','oid')}))
    counter=Counter()
    for p in validation:
        if counter[p['name']]>=3:continue
        choose(dict(image_id=p['image'],caption=p['text']),p)
        counter[p['name']]+=1
        if len(out)==64:break
    print(len(validation),counter)
    assert len(out)==len({norm(r['text']) for r in out})==64
    Path('validation.json').write_text(json.dumps(validation,separators=(',',':'))+'\n')
    Path('prompts.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
