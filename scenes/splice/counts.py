"""Exploratory count test on explicit number words. Inference only in the evaluation venv."""
import json,sys,hashlib
from pathlib import Path
from report import read
CASES={6:('cat',2),17:('cup',2),18:('cup',2),43:('dog',2),52:('person',6),
       57:('person',2),61:('person',3),72:('person',2),95:('kite',2)}

def measure():
    import torch
    from PIL import Image
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    prep=w.transforms()
    output={}
    with torch.inference_mode():
        for m,rows in read('fresh_hashes').items():
            out=output[m]={}
            for i,(cls,n) in CASES.items():
                batch=[]
                for j in range(2):
                    k=f'{i:02d}-{j}'
                    path=Path('fresh',m,k+'.png')
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==rows[k][0]
                    with Image.open(path) as im:batch.append(prep(im.convert('RGB')).cuda())
                for j,res in enumerate(model(batch)):
                    boxes=zip(res['labels'].tolist(),res['scores'].tolist(),res['boxes'].tolist())
                    out[f'{i:02d}-{j}']=[[w.meta['categories'][l],s,b] for l,s,b in boxes if s>=.30]
    Path('boxes.json').write_text(json.dumps(output,separators=(',',':'))+'\n')

def report():
    for m,rows in read('boxes').items():
        for t in [.3,.5,.7]:
            hits=[]
            for i,(cls,n) in CASES.items():
                for j in range(2):
                    detections=rows[f'{i:02d}-{j}']
                    hits.append(sum(c==cls and s>=t for c,s,_ in detections)==n)
            print(m,t,sum(hits),'/',len(hits),' '.join(str(int(a)+int(b)) for a,b in zip(hits[::2],hits[1::2])))
if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    report()
