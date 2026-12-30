"""Independent object and visible contact estimates on final PNGs."""
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.transforms.functional import to_tensor

def contact(a,b):
    # Count the lower contour columns that approach the support from above.
    # Ignore pixels outside the image and allow a small segmentation error.
    y,x=np.nonzero(a)
    v,u=np.nonzero(b)
    if len(x)<16 or len(u)<16:return None
    xs=np.unique(x)
    ys=a.shape[0]-1-np.argmax(a[::-1,xs],axis=0)
    floor=np.concatenate([b,np.zeros((32,b.shape[1]),bool)])
    yy=ys[:,None]+np.arange(-2,33)
    proximity=floor[yy.clip(0,len(floor)-1),xs[:,None]]
    rates=[float(proximity[:,:k+3].any(1).mean()) for k in [4,16,32]]
    return dict(close=rates,overlap=int((a&b).sum())/len(x),above=bool(y.mean()<v.mean()),
                bottom=float(ys.mean()),base_area=int(len(u)),object_area=int(len(x)))

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    w=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    labels=w.meta['categories']
    model=maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    out={};touch={}
    with torch.inference_mode():
        for folder in sorted(Path('out').iterdir()):
            files=sorted(folder.glob('*.png'))
            assert len(files)==2*len(prompts)
            for i in range(0,len(files),3):
                batch=[]
                for f in files[i:i+3]:
                    with Image.open(f) as img:
                        assert img.size==(1024,1024)
                        batch.append(to_tensor(img.convert('RGB')).cuda())
                for f,pred in zip(files[i:i+3],model(batch)):
                    record={};masks={}
                    prompt=prompts[int(f.stem[:2])]
                    wanted=[prompt.get('label'),prompt.get('target')]
                    for j,(k,s,box) in enumerate(zip(pred['labels'].tolist(),pred['scores'].tolist(),pred['boxes'].tolist())):
                        name=labels[k]
                        if name in record or s<.1:continue
                        record[name]=[s,*box]
                        if name in wanted:masks[name]=pred['masks'][j,0].cpu().numpy()>=.5
                    key=folder.name+'/'+f.stem
                    out[key]=record
                    if prompt['group']=='support':
                        touch[key]=contact(*(masks[n] for n in wanted)) if all(n in masks for n in wanted) else None
            print(folder,flush=True)
    for name,rows in [('detections',out),('contacts',touch)]:
        Path(name+'.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
if __name__=='__main__':main()
