"""External keypoint diagnostic. Never used to generate or select a scene."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
def read(name):return json.loads(Path(name+'.json').read_text())
def save(name,x):Path(name+'.json').write_text(json.dumps(x,separators=(',',':'))+'\n')
def infer():
    import torch
    from PIL import Image
    from torchvision.models.detection import keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights
    w=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    model=keypointrcnn_resnet50_fpn(weights=w).eval().cuda()
    tasks=[]
    for m,hashes in read('focus_hashes').items():
        for k in sorted(hashes):
            if read('focus')[int(k[:2])]['task']=='posture':
                tasks.append(('focus',m,k,hashes[k][0]))
    rows={}
    with torch.inference_mode():
        for start in range(0,len(tasks),4):
            part=tasks[start:start+4]
            images=[]
            for g,m,k,digest in part:
                p=Path(g,m,k+'.png')
                assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
                images.append(w.transforms()(Image.open(p).convert('RGB')).cuda())
            for (g,m,k,digest),o in zip(part,model(images)):
                score=float(o['scores'][0]) if len(o['scores']) else 0.
                pred=np.round(o['keypoints'][0,[0,*range(5,17)],:2].cpu().numpy().astype(float),3).tolist() if score else []
                rows['/'.join((g,m,k))]=[score,pred]
            if start%100==0:print(start,len(tasks),w)
    save('keypoint_rows',rows)
if __name__=='__main__':infer()
