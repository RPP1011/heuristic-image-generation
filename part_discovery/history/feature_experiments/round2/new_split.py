"""Create an additional disjoint pointing benchmark and cache the frozen grids."""
from encode_cpu import process
from dataset import *
from sources import download
import random,ijson
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
def main(path):
    archive=Path(path)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80'
    z=zipfile.ZipFile(archive)
    def stream(key):
        with z.open('paco_lvis_v1_train.json') as a: yield from ijson.items(a,key+'.item',use_float=True)
    prior=set(sum(load('groups').values(),[]))
    names={m['id']:m['file_name'] for m in stream('images')}
    masks={k:defaultdict(list) for k in [2444,2447]}
    for ann in stream('annotations'):
        i=ann['image_id'];k=ann['category_id']
        if k in masks and i not in prior and not ann['iscrowd']:masks[k][i].append(ann['segmentation'])
    cars=sorted(masks[2444])
    bikes=sorted(set(masks[2447])-set(cars))
    random.Random(401).shuffle(bikes)
    groups={'new_cars':cars,'new_bikes':bikes[:200]}
    ids=sum(groups.values(),[])
    print('counts',len(cars),len(bikes),len(ids),flush=True)
    rows=[dict(id=i,file=names[i]) for i in ids]
    random.Random(944).shuffle(rows)
    save('round2/new_groups',groups)
    save('round2/new_masks',{i:masks[2444].get(i) or masks[2447][i] for i in ids})
    save('round2/new_sources',rows)
    with ProcessPoolExecutor(2) as pool, ThreadPoolExecutor(16) as dl:
        futures=[]
        for j,_ in enumerate(dl.map(download,rows)):
            futures.append(pool.submit(process,rows[j]['id']))
            if j%50==0:print(j,'queued',flush=True)
        for f in futures:f.result()
    hashes={i:hashlib.sha256(Path(f'photos/{i}.jpg').read_bytes()).hexdigest() for i in ids}
    assert len(set(hashes.values()))==len(rows) and not set(hashes.values()).intersection(load('source_sha256').values())
    save('round2/new_hashes',hashes)
    save('round2/blind_tmp',[r['id'] for r in rows])
    Path('round2/blind_tmp.json').replace('round2/blind.json')
    print('ready')
if __name__=='__main__':main(sys.argv[1])
