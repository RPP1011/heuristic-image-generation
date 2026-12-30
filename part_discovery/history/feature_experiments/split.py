import json,zipfile,sys,random,hashlib
from pathlib import Path
from collections import defaultdict
def main(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80'
    z=zipfile.ZipFile(path)
    d=json.loads(z.read('paco_lvis_v1_train.json'))
    exclude={a['id'] for a in json.load(open('boxes.json'))}
    names={a['id']:a['file_name'] for a in d['images']}
    wheels=defaultdict(list)
    cars=set()
    for a in d['annotations']:
        if a['category_id']==207:cars.add(a['image_id'])
        if a['category_id']==2444 and not a['iscrowd']:
            wheels[a['image_id']].append(a['segmentation'])
    ids=sorted(set(wheels)-exclude)
    print('Annotated car wheels',len(ids),'car images',len(cars),'total',len(names),'overlap',len(set(wheels)&exclude),flush=True)
    random.Random(281).shuffle(ids)
    train=[dict(id=i,file=names[i],masks=wheels[i]) for i in ids[:1200]]
    Path('train.json').write_text(json.dumps(train))
    other=sorted(set(names)-exclude-set(wheels))
    random.Random(392).shuffle(other)
    Path('other.json').write_text(json.dumps([dict(id=i,file=names[i]) for i in other[:400]]))
if __name__=='__main__':main(sys.argv[1])
