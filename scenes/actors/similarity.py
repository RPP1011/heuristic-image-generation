"""External similarity screen. No image embeddings are loaded by the renderer."""
from pathlib import Path
import json
import open_clip
from PIL import Image
import numpy as np
import torch
from hashlib import sha256

def main():
    ids=json.loads(Path('gallery.json').read_text())
    hashes={f:h for h,f in (r.split() for r in Path('hashes.txt').read_text().splitlines())}
    files=sorted(hashes)
    gallery=[Path('cache')/f'{k:012d}.jpg' for k in ids]
    assert len(files)==1536
    for f in files:assert sha256((Path('out')/f).read_bytes()).hexdigest()==hashes[f]
    paths=gallery+[Path('out')/f for f in files]
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    vec=[]
    with torch.inference_mode():
        for i in range(0,len(paths),48):
            batch=[]
            for path in paths[i:i+48]:
                with Image.open(path) as pic:batch.append(prep(pic.convert('RGB')))
            vec.extend(model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy())
            if i%480==0:print(i,flush=True)
    x=np.stack(vec)
    v=x[len(ids):]
    sim=v@x[:len(ids)].T
    result={}
    for i,f in enumerate(files):
        j=int(sim[i].argmax())
        result[f]=dict(source_id=ids[j],cosine=float(sim[i,j]),source_sha256=sha256(gallery[j].read_bytes()).hexdigest())
    Path('similarity.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
if __name__=='__main__':main()
