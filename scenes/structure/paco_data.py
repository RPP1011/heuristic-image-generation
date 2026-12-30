"""Build a part graph from human PACO-LVIS annotations. Use COCO train2017 photos only."""
from collections import defaultdict,Counter
from pathlib import Path
import json,zipfile,hashlib

ALIASES={'ball':'sports ball','car_(automobile)':'car','cellular_telephone':'cell phone','glass_(drink_container)':'wine glass','laptop_computer':'laptop','remote_control':'remote','table':'dining table','microwave_oven':'microwave','mouse_(computer_equipment)':'mouse','television_set':'tv'}
COMMON='handbag bicycle book bottle bowl chair cup dog knife scissors bench clock spoon vase'.split()
for name in COMMON:ALIASES[name]=name
def load(split='train'):
    with zipfile.ZipFile('paco.zip') as z:d=json.loads(z.read('paco_lvis_v1_'+split+'.json'))
    names={r['id']:r['name'] for r in d['categories']}
    images={i['id']:dict(i,file_name=i['coco_url'].split('/')[-1]) for i in d['images'] if '/train2017/' in i['coco_url']}
    groups=defaultdict(list)
    parts=defaultdict(list)
    for r in d['annotations']:
        k=names[r['category_id']]
        if r['image_id'] not in images or k.split(':')[0] not in ALIASES:continue
        if ':' in k:
            r['part']=k.split(':')[1]
            parts[r['obj_ann_id']].append(r)
        else:
            img=images[r['image_id']]
            x,y,w,h=r['bbox']
            if min(w,h)<18 or r['area']<1000:continue
            r['im']=img
            r['touch']=int(x<2 or y<2 or x+w>img['width']-2 or y+h>img['height']-2)
            groups[ALIASES[k]].append(r)
    for name,rows in groups.items():
        for r in rows:
            r['parts']=[p for p in parts[r['id']] if p['area']>=max(20,.006*r['area'])]
    return groups

if __name__=='__main__':
    groups=load()
    print(sum(len(v) for v in groups.values()),'objects')
    for name,rows in sorted(groups.items()):
        p=[r for r in rows if len({q['part'] for q in r['parts']})>=2]
        print(name,len(rows),len(p),sum(r['im']['license'] in (4,5) for r in p),Counter(x['part'] for r in p for x in r['parts']).most_common(4))
    print(Counter(type(x['segmentation']).__name__ for rows in groups.values() for r in rows for x in [r]+r['parts']))
