"""External mask-distance diagnostic. The generator never reads predictions."""
import hashlib,json
from pathlib import Path
from PIL import Image
import torch
from report import read
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights

def measure():
    w=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    net=maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    cats=w.meta['categories']
    prep=w.transforms()
    prompts=read('focus')
    hashes=read('focus_hashes')
    jobs=[(m,k) for m in hashes for k in sorted(hashes[m])]
    out={}
    with torch.inference_mode():
        for start in range(0,len(jobs),2):
            batch=jobs[start:start+2]
            X=[]
            for m,k in batch:
                path=Path('focus',m,k+'.png')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[m][k][0]
                with Image.open(path) as im:X.append(prep(im.convert('RGB')).cuda())
            for (m,k),pred in zip(batch,net(X)):
                target=prompts[int(k[:2])]['props'][0]
                labels=pred['labels'].tolist()
                masks=[]
                key=m+'/'+k
                rec=out[key]={'distance':None,'scores':[]}
                for name in ['person',target]:
                    idx=cats.index(name)
                    if idx not in labels:
                        rec['scores'].append(0.)
                        continue
                    j=labels.index(idx)
                    score=float(pred['scores'][j])
                    rec['scores'].append(score)
                    mask=pred['masks'][j,0]>.5
                    if score<.5 or not mask.any():continue
                    masks.append(mask)
                if len(masks)==2:
                    # Raster-space minimum separation at 1/4 resolution.
                    # Chunk the reduction so large silhouettes stay within memory.
                    a,b=torch.nn.functional.max_pool2d(torch.stack(masks).float(),4).bool()
                    y,x=torch.where(a)
                    h=float(y.max()-y.min()+1)
                    if (a&b).any():gap=0.
                    else:
                        U=torch.nonzero(a).float();V=torch.nonzero(b).float()
                        gap=min(float(torch.cdist(q,V).min()) for q in U.split(512))
                    rec['distance']=round(gap/h,6)
                    rec['height']=int(h)
            if start%64==0:print('mask',start,len(jobs),flush=True)
    Path('proximity.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':measure()
