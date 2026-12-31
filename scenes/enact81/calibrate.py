"""Independent test of the posture readout on held-out annotated people."""
import json,zipfile,re,numpy as np,sys
from collections import defaultdict
from plan import read,save

def drop(xy):
    xy=np.array(xy)
    torso=np.linalg.norm(xy[1:3].mean(0)-xy[7:9].mean(0))
    return float((xy[9:11,1].mean()-xy[7:9,1].mean())/max(1.,torso))
def evaluate():
    skip={p['image'] for n in ['holdout','natural'] for p in read(n) if 'image' in p}
    words=defaultdict(set);actors=defaultdict(list)
    with zipfile.ZipFile('anno.zip') as z:
        for c in json.load(z.open('annotations/captions_val2017.json'))['annotations']:
            i=c['image_id']
            if i in skip:continue
            t=c['caption'].lower()
            if not re.search(r'\b(man|woman|girl|boy|person|child|lady|guy)\b',t):continue
            words[i].update(re.findall(r'\b(sitting|standing)\b',t))
        for v in json.load(z.open('annotations/person_keypoints_val2017.json'))['annotations']:
            i=v['image_id']
            if len(words[i])!=1 or v['iscrowd'] or v['area']<2700:continue
            actors[i].append(v)
    rows=[]
    for i,people in sorted(actors.items()):
        if len(people)!=1:continue
        v=people[0]
        xy=np.array(v['keypoints']).reshape(17,3)[[0,*range(5,17)]]
        if min(xy[[1,2,7,8,9,10],2])<1:continue
        rows.append(dict(image=i,annotation=v['id'],label=next(iter(words[i])),drop=round(drop(xy[:,:2]),6)))
    save('calibration_rows',rows)
def summary():
    rows=read('calibration_rows')
    v={}
    for label in ('sitting','standing'):
        x=np.array([r['drop'] for r in rows if r['label']==label])
        v[label]=dict(n=len(x),median=round(float(np.median(x)),4),correct=int(((x>=.55)==(label=='standing')).sum()))
    print(v);save('calibration',v)
if __name__=='__main__':
    if '--report' not in sys.argv:evaluate()
    summary()
