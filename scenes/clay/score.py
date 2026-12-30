"""Caption matching, aesthetic proxy and diversity. External evaluator only."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from PIL import Image
import torch
import open_clip
import numpy as np


def main():
    from prompts import HOSTS,LABELS,ROLES
    prompts=json.loads(Path('prompts.json').read_text())
    rows=[json.loads(x) for x in Path('traces.jsonl').read_text().splitlines()]
    rows=[r for r in rows if 'error' not in r]
    rows.extend(dict(method='reference',key=f"{i:02d}-{j}") for i in range(len(prompts)) for j in (0,1))
    weights=Path('aesthetic.pth')
    if not weights.exists():
        urlretrieve('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_32_linear.pth',weights)
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f'
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    head=torch.load(weights,weights_only=True,map_location='cpu')
    files=[Path('out')/r['method']/(r['key']+'.png') for r in rows]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        text=model.encode_text(token([p['text'] for p in prompts]).cuda(),normalize=True).cpu().numpy()
        def embeddings(words):
            return model.encode_text(token(words).cuda(),normalize=True).cpu().numpy()
        nouns=embeddings(['an image of a '+k for k in HOSTS])
        features=embeddings(['an object with '+k for k in LABELS])
        vectors=[]
        for start in range(0,len(files),48):
            pics=[]
            for path in files[start:start+48]:
                with Image.open(path) as im:
                    assert im.size==(1024,1024)
                    pics.append(prep(im.convert('RGB')))
            vectors.extend(model.encode_image(torch.stack(pics).cuda(),normalize=True).cpu().numpy())
    by={(r['method'],r['key']):v for r,v in zip(rows,vectors)}
    out=[]
    for (m,k),vec in by.items():
        idx=int(k[:-2])
        sim=text@vec
        row=dict(method=m,key=k,align=float(sim[idx]),rank=int(1+(sim>sim[idx]).sum()),
                 aesthetic=float(head['weight'][0].numpy()@vec+head['bias'][0].item()))
        if k.endswith('0'):
            row['seed_distance']=1-float(vec@by[m,k[:-1]+'1'])
        subset=sim[:96] if idx<96 else sim[96:]
        row['split_rank']=int(1+(subset>sim[idx]).sum())
        if 'host' in prompts[idx]:
            p=prompts[idx]
            cos=nouns@vec
            row['noun_rank']=int(1+(cos>cos[HOSTS.index(p['host'])]).sum())
            row['noun_guess']=HOSTS[int(np.argmax(cos))]
            row['roles']=[ROLES[i] for i in np.argsort(-(features@vec))]
        if idx<72:
            other=f'{idx^1:02d}-{k[-1]}'
            if (m,other) in by:
                row['pair_distance']=1-float(vec@by[m,other])
                row['margin']=float(sim[idx]-sim[idx^1])
        out.append(row)
    Path('scores.json').write_text(json.dumps(out)+'\n')
    print(len(out),'scores')


if __name__=='__main__':
    main()
