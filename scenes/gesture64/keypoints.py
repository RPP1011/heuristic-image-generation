"""External evaluator only. Recover visible people and measure projected limb agreement."""
import torch,numpy as np,json
from pathlib import Path
from PIL import Image
from torchvision.models.detection import keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights
from report import read

def main():
    w=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    model=keypointrcnn_resnet50_fpn(weights=w).cuda().eval()
    prep=w.transforms()
    poses=[0]+list(range(5,17))
    H=read('natural_hashes')
    result={}
    for m,keys in H.items():
        if m!='reference':plans=read('natural_'+m)
        with torch.inference_mode():
            for k in keys:
                with Image.open(Path('natural',m,k+'.png')) as im:x=prep(im.convert('RGB')).cuda()
                det=model([x])[0]
                keep=det['scores']>=.5
                xy=det['keypoints'][keep][:,poses,:2].cpu().numpy()
                row=result[m+'/'+k]=dict(count=len(xy))
                if m=='reference':continue
                actors=[l['figure'] for l in plans[k]['layers'] if 'figure' in l]
                if len(actors)==1:
                    q=actors[0]
                    # Keypoint labels can swap left and right in profile.
                    def acc(a):
                        diff=np.linalg.norm(a-np.array(q['xy']),axis=2)
                        return int((diff<=q['scale']*.35).sum(1).max(initial=0))
                    row['matched']=max(acc(xy),acc(xy[:,[0,2,1,4,3,6,5,8,7,10,9,12,11]]))
        print(m,len(result),flush=True)
    Path('keypoints.json').write_text(json.dumps(result,sort_keys=True)+'\n')
if __name__=='__main__':main()