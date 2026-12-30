from pathlib import Path
import numpy as np, json,hashlib,zipfile,sys
from pycocotools import mask as rle
def load(key):return json.loads(Path(key+'.json').read_text())
def save(key,x):Path(key+'.json').write_text(json.dumps(x,indent=2))
def main(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='02ac4edb22c251e07853e6231d69aec3fad0a180f03de2f8c880650322debc80'
    z=zipfile.ZipFile(path);a=load('boxes');frames=load('fullframe')
    assert [v['id'] for v in a]==[v['id'] for v in frames]
    byid={r['id']:r for r in a};masks={}
    for split in ['val','test']:
        obj=json.loads(z.read('paco_lvis_v1_'+split+'.json'))
        for ann in obj['annotations']:
            i=ann['image_id']
            if i not in byid or ann['category_id'] not in (2444,2447) or ann['iscrowd']:continue
            m=byid[i]
            expected=np.array(m['rects'][0])*m['sz']+[m['l'],m['top'],0,0]
            if np.allclose(expected,ann['bbox']):
                assert i not in masks
                masks[i]=[ann['segmentation']]
        del obj
    assert len(masks)==501
    train=load('train');other=load('other')
    sets={g:[v['id'] for v in a if v['split']==s and v['kind']==k] for g,s,k in [('cal','val','car'),('cars','test','car'),('bikes','test','bike')]}
    sets['reserve']=[m['id'] for m in train[900:]]
    sets['extra']=[m['id'] for m in train[:900]]
    sets['discover']=[m['id'] for m in other[:320]]
    sets['validate']=[m['id'] for m in other[320:]]
    assert sum(map(len,sets.values()))==len(set(sum(sets.values(),[])))==2101
    save('groups',sets)
    masks.update({v['id']:v['masks'] for v in train})
    save('targets',masks)
    print({g:len(v) for g,v in sets.items()})
def target(i,annotations):
    return rle.decode(rle.merge(annotations[str(i)])).astype(bool)
def check(m,xy):
    h,w=m.shape
    x,y=np.floor(np.asarray(xy)*[w,h]).astype(int).T
    return m[y,x]
if __name__=='__main__':main(sys.argv[1])
