"""External image-space contact proxy using a pose detector and object segmenter."""
from pathlib import Path
import numpy as np,torch,json,hashlib,sys
from torchvision.models.detection import (keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights)
from torchvision.transforms.functional import pil_to_tensor
from PIL import Image

def observe():
    h=json.loads(Path('natural_hashes.json').read_text())
    prompts=json.loads(Path('natural.json').read_text())
    weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    cats=weights.meta['categories']
    detect=maskrcnn_resnet50_fpn_v2(weights=weights,box_detections_per_img=15).eval().cuda()
    pose=keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT,box_detections_per_img=5).eval().cuda()
    records={};cache={}
    with torch.inference_mode():
        for m,group in h.items():
            for k,(digest,_) in group.items():
                r=prompts[int(k[:2])]
                category=r['pair'][1]
                if (digest,category) in cache:
                    records[m+'/'+k]=cache[digest,category];continue
                path=Path('natural',m,k+'.png')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
                with Image.open(path) as im:x=pil_to_tensor(im.convert('RGB')).cuda()/255
                job=pose([x])[0]
                seg=detect([x])[0]
                person=float(job['scores'][0]) if len(job['scores']) else 0.
                winner=next((i for i,label in enumerate(seg['labels'].tolist()) if cats[label]==category),None)
                prop=0. if winner is None else float(seg['scores'][winner])
                entry=dict(person=round(person,6),prop=round(prop,6))
                if person>=.5 and prop>=.5:
                    a=job['keypoints'][0,:,:2].cpu().numpy()
                    torso=float(np.linalg.norm(a[5:7].mean(0)-a[11:13].mean(0)))
                    vs,us=np.where(seg['masks'][winner,0].cpu().numpy()>=.5)
                    if len(vs) and torso>=10:
                        def gap(xy):
                            return round(float(min(np.sqrt(((us-u)**2+(vs-v)**2).min()) for u,v in xy)/torso),5)
                        entry.update(scale=round(torso,4),hand=gap(a[9:11]),foot=gap(a[15:17]),seat=gap([a[11:13].mean(0)]),
                          joints=a[[9,10,11,12,15,16]].round(3).tolist())
                records[m+'/'+k]=cache[digest,category]=entry
            print(m,len(records),flush=True)
    Path('observed.json').write_text(json.dumps(records,sort_keys=True,separators=(',',':'))+'\n')
if __name__=='__main__':observe()
