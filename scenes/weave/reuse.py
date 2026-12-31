"""Compare outputs to the attributed training cache. Independent of ranking and synthesis."""
from pathlib import Path
import json,hashlib
from PIL import Image
import numpy as np,torch,open_clip
from report import read
def verify(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return path
def main():
    credits=read('credits')
    tags=[r['image'] for r in credits]
    photos=[verify(Path('cache',f'{r["image"]:012d}.jpg'),r['sha256']) for r in credits]
    H=read('fresh_hashes')
    keys=[(m,k) for m in H for k in sorted(H[m])]
    paths=[verify(Path('fresh',m,k+'.png'),H[m][k][0]) for m,k in keys]
    net,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    net.eval()
    data=[]
    files=photos+paths
    with torch.inference_mode():
        for j in range(0,len(files),32):
            batch=[]
            for p in files[j:j+32]:
                with Image.open(p) as im:batch.append(prep(im.convert('RGB')))
            data.extend(net.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy())
            if j%320==0:print('encoded',j,len(files))
    V=np.array(data)
    M=V[len(tags):]@V[:len(tags)].T
    info={m:read(m+'_trace') for m in ['weave','bag']}
    result={}
    for (m,k),sim,p in zip(keys,M,paths):
        ids=info['bag' if m=='bag' else 'weave'][k]['ids']
        source=tags.index(ids[0])
        i=int(sim.argmax())
        result[m+'/'+k]=dict(nearest=tags[i],max=float(sim[i]),own=float(sim[source]),rank=int(1+(sim>sim[source]).sum()),
                            donor=max(float(sim[tags.index(z)]) for z in ids[1:]))
    Path('neighbors.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
if __name__=='__main__':main()
