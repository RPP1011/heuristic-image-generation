"""External image-only diagnostics. Never import these models in generation."""
from pathlib import Path
import json
from PIL import Image
import numpy as np
import torch
from torchvision.models.detection import (keypointrcnn_resnet50_fpn,maskrcnn_resnet50_fpn_v2,
    MaskRCNN_ResNet50_FPN_V2_Weights)
from torchvision.transforms.functional import to_tensor

targets=['bicycle','horse','motorcycle','elephant','bench','chair',
         'umbrella','suitcase','cup','teddy bear','bottle','tennis racket']

def main():
    people=keypointrcnn_resnet50_fpn(weights='DEFAULT').eval().cuda()
    weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    objects=maskrcnn_resnet50_fpn_v2(weights=weights).eval().cuda()
    classes=weights.meta['categories']
    records=[]
    for method in ['plan','blind','action','distinct','contact','reference']:
        for i in range(56):
            for j in range(2):
                key=f'{i:02d}-{j}'
                r=dict(method=method,key=key,person=0.,obj=0.,distance=None)
                records.append(r)
                path=Path('out')/method/(key+'.png')
                if not path.exists():continue
                with Image.open(path) as img:im=to_tensor(img.convert('RGB')).cuda()
                with torch.inference_mode():
                    pred=people([im])[0]
                    if len(pred['scores']):
                        r['person']=float(pred['scores'][0])
                    if i>=24:continue
                    det=objects([im])[0]
                    label=targets[i//2]
                    ids=(det['labels']==classes.index(label)).nonzero()
                    if not len(ids):continue
                    idx=int(ids[0,0])
                    r['obj']=float(det['scores'][idx])
                    if r['person']==0:continue
                    points=pred['keypoints'][0,:,:2].cpu().numpy()
                    r['points']=points.tolist()
                    x,y,w,h=pred['boxes'][0].tolist()
                    height=max(1,h-y)
                    xy=(det['masks'][idx,0]>.5).nonzero().flip(1).cpu().numpy()
                    if not len(xy):continue
                    test=points[9:11] if i>=12 else points[11:13].mean(0,keepdims=True)
                    delta=xy[:,None,:]-test[None,:,:]
                    r['distance']=float(np.sqrt(np.min((delta**2).sum(2)))/height)
        print(method,flush=True)
        Path('contacts.json').write_text(json.dumps(records)+'\n')
if __name__=='__main__':main()
