"""Independent COCO category check for named objects. Evaluation only."""
import json,sys,re,hashlib,zipfile
from pathlib import Path

def targets():
    with zipfile.ZipFile('anno.zip') as z:
        meta=json.load(z.open('annotations/instances_val2017.json'))
    vocab={r['id']:r['name'] for r in meta['categories']}
    extra={'person':'man men woman women people child children boy girl player surfer skier rider adult',
           'sports ball':'ball','dining table':'table','airplane':'plane','couch':'sofa',
           'refrigerator':'fridge','tv':'television','donut':'doughnut','bicycle':'bike',
           'motorcycle':'motorbike','cell phone':'phone','tennis racket':'racket racquet'}
    labels={}
    for r in meta['annotations']:
        if not r['iscrowd']:labels.setdefault(r['image_id'],set()).add(r['category_id'])
    rows={}
    for p in json.loads(Path('holdout.json').read_text()):
        if p['group']!='coco':continue
        wanted={}
        for k in sorted(labels.get(p['image'],set())):
            noun=vocab[k]
            if any(re.search(r'\b'+term+r'(?:s|es)?\b',p['text'],re.I) for term in [noun]+extra.get(noun,'').split()):
                wanted[k]=noun
        if wanted:rows[str(p['index'])]=dict(image=p['image'],wanted=wanted)
    Path('fresh_targets.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(len(rows),sum(len(r['wanted'])>=2 for r in rows.values()))

if __name__=="__main__":targets()
