"""Evaluation only. Localize a person independently of the prop mask. No planner inputs."""
from pathlib import Path
from PIL import Image
import numpy as np,hashlib,json,torch
from torchvision.models.detection import (keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights)
import sys

def read(k):return json.loads(Path(k+'.json').read_text())
def main(g):
    kp=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    mask=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    human=keypointrcnn_resnet50_fpn(weights=kp,box_detections_per_img=5).eval().cuda()
    object_model=maskrcnn_resnet50_fpn_v2(weights=mask,box_detections_per_img=16).eval().cuda()
    labels=mask.meta['categories']
    ps=read(g);hashes=read(g+'_hashes');jobs={}
    for m,items in hashes.items():
        for k,(digest,_) in sorted(items.items()):
            wanted=ps[int(k[:2])]['pair'][1]
            path=Path(g,m,k+'.png')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            jobs.setdefault((digest,wanted),[]).append((path,m+'/'+k))
    output={}
    keys=list(jobs)
    with torch.inference_mode():
        for start in range(0,len(keys),2):
            chunk=keys[start:start+2]
            images=[]
            for key in chunk:
                with Image.open(jobs[key][0][0]) as im:
                    assert im.size==(1024,1024)
                    images.append(kp.transforms()(im.convert('RGB')).cuda())
            pose=human(images)
            detected=object_model(images)
            for key,p,d in zip(chunk,pose,detected):
                wanted=key[1]
                obj=next((j for j,c in enumerate(d['labels'].tolist()) if labels[c]==wanted),None)
                r=dict(person=round(float(p['scores'][0]),5) if len(p['scores']) else 0.,
                    prop=round(float(d['scores'][obj]),5) if obj is not None else 0.)
                if r['person']>=.5 and r['prop']>=.5:
                    a=p['keypoints'][0,:,:2].cpu().numpy()
                    box=p['boxes'][0].cpu().numpy()
                    scale=max(1.,float(max(box[2:]-box[:2])))
                    xy=np.vstack([a[[0,*range(5,17)]],a[11:13].mean(0),a[5:7].mean(0)])
                    pix=np.argwhere(d['masks'][obj,0].cpu().numpy()>=.5)[:,::-1].astype('f')
                    if len(pix):
                        ds=[float(np.sqrt(((pix-point)**2).sum(1).min())/scale) for point in xy]
                        r.update(gap=min(round(v,5) for v in ds),landmark=int(np.argmin(ds)),
                            extremity=round(min(ds[j] for j in [5,6,11,12]),5),area=len(pix))
                for _,name in jobs[key]:output[name]=r
            if start%100==0:print(g,start,len(keys),flush=True)
    Path(g+'_contact.json').write_text(json.dumps(output,sort_keys=True,separators=(',',':'))+'\n')
    print(g,len(output),'MEASURED',flush=True)
if __name__=='__main__':main(sys.argv[1])
