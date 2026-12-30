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
    for p in json.loads(Path('prompts.json').read_text()):
        if p['group']!='coco':continue
        wanted={}
        for k in sorted(labels.get(p['image'],set())):
            noun=vocab[k]
            if any(re.search(r'\b'+term+r'(?:s|es)?\b',p['text'],re.I) for term in [noun]+extra.get(noun,'').split()):
                wanted[k]=noun
        if wanted:rows[str(p['index'])]=dict(image=p['image'],wanted=wanted)
    Path('targets.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(len(rows),sum(len(r['wanted'])>=2 for r in rows.values()))
def measure():
    from build import packed
    import torch,torchvision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    from PIL import Image
    from io import BytesIO
    w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    prep=w.transforms()
    data=json.loads(Path('targets.json').read_text())
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    hashes.update({'aligned/'+k+'.png':h for k,h in json.loads(Path('aligned.json').read_text()).items()})
    hashes.update({'literal/'+k+'.png':r['sha'] for k,r in json.loads(Path('subjects.json').read_text()).items()})
    scores={}
    print(torch.__version__,torchvision.__version__,w)
    with torch.inference_mode():
        for m in ['gather','anchor','aligned','literal','reference']:
            for i,v in data.items():
                names=[m+'/'+i+'-'+str(j)+'.png' for j in (0,1)]
                images=[]
                for key in names:
                    raw=(Path('out')/key).read_bytes()
                    assert hashlib.sha256(raw).hexdigest()==hashes[key]
                    images.append(prep(Image.open(BytesIO(raw)).convert('RGB')).cuda())
                for key,pred in zip(names,model(images)):
                    pairs=list(zip(pred['labels'].tolist(),pred['scores'].tolist()))
                    scores[key]={s:max([0.]+[p for c,p in pairs if c==int(k)]) for k,s in v['wanted'].items()}
            print(m,flush=True)
    Path('presence.json').write_text(json.dumps(scores,indent=1)+'\n')
    report()
def report():
    d=json.loads(Path('presence.json').read_text())
    for t in [.3,.5,.7]:
        print('threshold',t,'named hits, targets, all present, images, multi-class all present, multi-class images')
        for m in ['gather','anchor','aligned','literal','reference']:
            a=[[x>=t for x in v.values()] for k,v in d.items() if k.startswith(m+'/')]
            b=[v for v in a if len(v)>1]
            print(m,sum(map(sum,a)),sum(map(len,a)),sum(map(all,a)),len(a),sum(map(all,b)),len(b))
if __name__=='__main__':{'targets':targets,'measure':measure,'report':report}[sys.argv[1]]()
