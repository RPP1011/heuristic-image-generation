"""Independent visual recognition and same-view similarity screen."""
import json,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
import torch,open_clip

def main():
    checks=json.loads(Path('fit.json').read_text())
    hashes=json.loads(Path('object_hashes.json').read_text())
    names=sorted(set(r['category'] for r in checks.values()))
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    keys=sorted(hashes)
    vectors=[]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        labels=token(['a photo of '+n for n in names]).cuda()
        language=model.encode_text(labels,normalize=True).cpu().numpy()
        for start in range(0,len(keys),48):
            batch=[]
            for k in keys[start:start+48]:
                path=Path('objects')/(k+'.png')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[k]
                with Image.open(path) as im:batch.append(prep(im.convert('RGB')))
            vectors.extend(model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy())
    data={}
    vec=dict(zip(keys,vectors))
    for k,x in vec.items():
        mode,src=k.split('/')
        label=checks[src]['category']
        score=x@language.T
        data[k]=[1+int((score>score[names.index(label)]).sum()),round(float(x@vec['source/'+src]),6)]
    for mode in ['source','grid','regions','detail','remix']:
        v=np.array([r for k,r in data.items() if k.startswith(mode+'/')])
        print(mode,int((v[:,0]==1).sum()),np.median(v[:,1]))
    Path('object_scores.json').write_text(json.dumps(data,indent=1)+'\n')
if __name__=='__main__':main()
