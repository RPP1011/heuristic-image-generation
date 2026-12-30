"""Compile a non-neural catalog of person poses and nearby labeled objects.
Uses only training annotations, never the photos or validation captions.
"""
import json,zipfile,re,random,hashlib
from collections import defaultdict,Counter
from pathlib import Path
def main():
    with zipfile.ZipFile('anno.zip') as z:
        poses={}
        for r in json.load(z.open('annotations/person_keypoints_train2017.json'))['annotations']:
            if r['num_keypoints']<15:continue
            k=r['keypoints']
            if not all(k[3*i+2] for i in [0,*range(5,17)]):continue
            x,y,w,h=r['bbox']
            if min(w,h)<60:continue
            idx=r['image_id']
            if idx in poses and poses[idx]['area']>r['area']:continue
            poses[idx]=dict(area=r['area'],bbox=r['bbox'],id=idx,
                pose=[[k[i*3],k[i*3+1]] for i in [0,*range(5,17)]])
        captions=defaultdict(Counter)
        stop=set('the and that are has his her she person man boy men woman girl people young small little child with from their while who this they other some there two one group for front looking'.split())
        for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']:
            if r['image_id'] in poses:
                captions[r['image_id']].update(set(re.findall('[a-z]{3,}',r['caption'].lower()))-stop)
        import ijson
        boxes=defaultdict(dict)
        names={c['id']:c['name'] for c in ijson.items(z.open('annotations/instances_train2017.json'),'categories.item')}
        for o in ijson.items(z.open('annotations/instances_train2017.json'),'annotations.item',use_float=True):
            idx=o['image_id'];name=names[o['category_id']]
            if idx not in poses or name=='person' or o['iscrowd']:continue
            x,y,w,h=o['bbox'];p,q,a,b=poses[idx]['bbox']
            if w*h<.012*a*b or w*h>6*a*b:continue
            if max(abs((x+w/2-p-a/2)/(a+w)),abs((y+h/2-q-b/2)/(b+h)))>.75:continue
            if name not in boxes[idx] or boxes[idx][name][0]<w*h:boxes[idx][name]=(w*h,o['bbox'])
    rows=[]
    for idx,o in sorted(poses.items()):
        x,y,w,h=o['bbox']
        def point(u,v):return [round((u-x)*210/max(w,h)),round((v-y)*210/max(w,h))]
        def box(b):
            u,v,a,c=b
            return [*point(u+a/2,v+c/2),round(max(a,c)*210/max(w,h))]
        tags=[k for k,v in sorted(captions[idx].items(),key=lambda p:(-p[1],p[0])) if v>=2][:10]
        if not tags:continue
        props={k:box(v[1]) for k,v in boxes[idx].items()}
        rows.append(dict(id=idx,joints=[point(*p) for p in o['pose']],tags=tags,boxes=props))
    random.Random(47293).shuffle(rows)
    rows=rows[:2400]
    raw=(json.dumps(rows,separators=(',',':'))+'\n').encode()
    Path('poses.json').write_bytes(raw)
    print(len(poses),len(rows),len(raw),hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
