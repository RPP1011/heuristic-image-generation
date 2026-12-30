"""External only. Read completed 1024 px images, never return features to the generator."""
import hashlib
from pathlib import Path
import json
from urllib.request import urlretrieve
from PIL import Image
import numpy as np
import open_clip
import torch


class Pictures(torch.utils.data.Dataset):
    def __init__(self,paths,preprocess):
        self.paths=paths
        self.preprocess=preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,i):
        path=self.paths[i]
        with Image.open(path) as im:
            if path.parts[0]=='out':
                assert im.size==(1024,1024)
            return self.preprocess(im.convert('RGB'))


def main():
    prompts=json.loads(Path('prompts.json').read_text())
    records=json.loads(Path('bank/model.json').read_text())
    plans=json.loads(Path('caption_draws.json').read_text())
    weights=Path('aesthetic.pth')
    if not weights.exists():
        urlretrieve('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_32_linear.pth',weights)
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f'
    head=torch.load(weights,map_location='cpu',weights_only=True)
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    keys=[]
    files=[]
    lookup={}
    for plan in plans:
        k=plan['key']
        for mode in ('reference','coarse','predict','coded','vector'):
            if mode!='reference' and 'error' in plan:
                continue
            keys.append((k,mode))
            files.append(Path(f'out/{mode}/{k}.png'))
        lookup[k]=[i for p in plan.get('program',[]) for i in p['ids']]
    files.extend(Path('bank')/r['image'] for r in records)
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        txt=model.encode_text(token([r['text'] for r in prompts]).to('cuda'),normalize=True).cpu().numpy()
        vectors=[]
        loader=torch.utils.data.DataLoader(Pictures(files,prep),batch_size=64,num_workers=4)
        for i,batch in enumerate(loader):
            vectors.append(model.encode_image(batch.to('cuda'),normalize=True).cpu().numpy())
            if i%10==0:
                print('batch',i,flush=True)
    all_vec=np.vstack(vectors)
    bank=all_vec[len(keys):]
    assert len(bank)==3200
    vec=dict(zip(keys,all_vec))
    scores=[]
    for (key,mode),v in vec.items():
        number=int(key[:2])
        sim=txt@v
        near=bank@v
        ids=lookup[key]
        row=dict(key=key,method=mode,alignment=float(sim[number]),rank=int(1+(sim>sim[number]).sum()),
                 aesthetic=float(head['weight'][0].numpy()@v+head['bias'][0].item()),
                 nearest=float(near.max()),nearest_id=int(near.argmax()))
        if ids:
            row['source_max']=float(near[ids].max())
            row['source_first']=row['nearest_id'] in ids
        if key.endswith('0'):
            row['distance']=float(1-v@vec[key[:3]+'1',mode])
        if prompts[number]['group']=='paired':
            row['margin']=float(sim[number]-sim[number^1])
        scores.append(row)
    Path('caption_scores.json').write_text(json.dumps(scores,indent=1)+'\n')
    print('scored',len(scores))


if __name__=='__main__':
    main()
