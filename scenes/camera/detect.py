"""External object-presence evaluation. This process never runs in the generator."""
import json
from pathlib import Path
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.transforms.functional import to_tensor
from PIL import Image

def main(folder_name='out',output='detections.json',count=192):
    w=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    labels=w.meta['categories']
    model=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    out={}
    with torch.inference_mode():
        for folder in sorted(Path(folder_name).iterdir()):
            files=sorted(folder.glob('*.png'))
            assert len(files)==count
            for i in range(0,len(files),4):
                batch=[]
                for f in files[i:i+4]:
                    with Image.open(f) as img:
                        assert img.size==(1024,1024)
                        batch.append(to_tensor(img.convert('RGB')).cuda())
                for f,pred in zip(files[i:i+4],model(batch)):
                    record={}
                    for k,s,box in zip(pred['labels'].tolist(),pred['scores'].tolist(),pred['boxes'].tolist()):
                        name=labels[k]
                        if name not in record and s>=.1:record[name]=[s,*box]
                    out[folder.name+'/'+f.stem]=record
            print(folder,flush=True)
    Path(output).write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
