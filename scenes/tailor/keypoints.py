"""Measure pose agreement outside the synthesis pipeline, only for a single planned actor."""
from pathlib import Path
from PIL import Image
from report import read
import json,hashlib
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights
def evaluate():
    weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    detect=keypointrcnn_resnet50_fpn(weights=weights).eval().cuda()
    prep=weights.transforms()
    hashes=read("focus_hashes")
    jobs=[(m,k) for m in ('perch','whole','tailor') for k in sorted(hashes[m]) if hashes[m][k][1]==1]
    points={}
    with torch.inference_mode():
        for start in range(0,len(jobs),2):
            batch=jobs[start:start+2]
            x=[]
            for m,k in batch:
                path=Path("focus",m,k+".png")
                assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[m][k][0]
                with Image.open(path) as im:x.append(prep(im.convert("RGB")).cuda())
            for (m,k),pred in zip(batch,detect(x)):
                # Always take the first (highest scoring) detection.
                s=pred['scores']
                points[m+'/'+k]=[float(s[0]),pred['keypoints'][0,[0,*range(5,17)],:2].tolist()] if len(s) else [0.,[]]
            if start%50==0:print("keypoints",start,len(jobs),flush=True)
    Path('keypoints.json').write_text(json.dumps(points,separators=(',',':'))+'\n')
if __name__=='__main__':evaluate()
