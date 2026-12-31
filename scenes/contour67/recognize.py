"""External recognition scores on isolated renders only, identical detection defaults."""
from pathlib import Path
import json,hashlib,torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
model=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
prep=w.transforms()
rows=json.loads(Path('isolated.json').read_text())
jobs=sorted({x['sha'] for r in rows.values() for x in r.values()})
scores={}
with torch.inference_mode():
    for start in range(0,len(jobs),2):
        batch=jobs[start:start+2]
        images=[]
        for h in batch:
            path=Path('isolated',h+'.png')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h
            with Image.open(path) as im:images.append(prep(im.convert('RGB')).cuda())
        for h,pred in zip(batch,model(images)):
            scores[h]={}
            for i,s in zip(pred['labels'].tolist(),pred['scores'].tolist()):
                name=w.meta['categories'][i]
                scores[h][name]=max(s,scores[h].get(name,0.))
Path('recognition.json').write_text(json.dumps(scores)+'\n')
print('RECOGNIZED',len(scores))
