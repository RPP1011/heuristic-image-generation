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
    from prompts import HELD,SEEN,PAIRS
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
        # Remove style cues and use identical half-image crops for every method.
        nouns=embeddings(['an image of the '+k for k in HELD+SEEN])
        sides=embeddings([s for pair in PAIRS for s in pair])
        spatial=[];regions=[];local=[]
        for r,f in zip(rows,files):
            i=int(r['key'][:2])
            if i>=24:continue
            with Image.open(f) as im:
                im=im.convert('RGB')
                boxes=[(0,0,512,1024),(512,0,1024,1024)] if i//2%2==0 else [(0,0,1024,512),(0,512,1024,1024)]
                for box in boxes:
                    crop=im.crop(box)
                    pad=Image.new('RGB',(1024,1024),(250,247,233))
                    pad.paste(crop,((1024-crop.width)//2,(1024-crop.height)//2))
                    regions.append(prep(pad))
            spatial.append((r['method'],r['key']))
        for i in range(0,len(regions),48):
            local.extend(model.encode_image(torch.stack(regions[i:i+48]).cuda(),normalize=True).cpu().numpy())
        loc={k:np.stack(local[2*j:2*j+2]) for j,k in enumerate(spatial)}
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
        idx=int(k[:2])
        sim=text@vec
        row=dict(method=m,key=k,align=float(sim[idx]),rank=int(1+(sim>sim[idx]).sum()),
                 aesthetic=float(head['weight'][0].numpy()@vec+head['bias'][0].item()))
        if k.endswith('0'):
            row['seed_distance']=1-float(vec@by[m,k[:3]+'1'])
        if 24<=idx<72:
            cos=nouns@vec
            row['noun_rank']=int(1+(cos>cos[idx-24]).sum())
            row['noun_guess']=(HELD+SEEN)[int(np.argmax(cos))]
        if idx<24:
            before,after=loc[m,k]
            a,b=sides[idx-idx%2:idx-idx%2+2]
            row['position']=float((before-after)@(a-b))*(1 if idx%2==0 else -1)
            other=f'{idx^1:02d}-{k[-1]}'
            if (m,other) in by:
                row['pair_distance']=1-float(vec@by[m,other])
                row['margin']=float(sim[idx]-sim[idx^1])
        out.append(row)
    Path('scores.json').write_text(json.dumps(out)+'\n')
    print(len(out),'scores')


if __name__=='__main__':
    main()
