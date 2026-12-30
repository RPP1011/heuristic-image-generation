"""Caption matching, aesthetic proxy and diversity. External evaluator only."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from PIL import Image
import torch
import open_clip
import numpy as np


def pigments(im,p):
    # Same fixed test on all methods. Require visible mass and separation.
    a=np.asarray(im.convert('RGB'),np.float32)/255
    r,g,b=a.transpose(2,0,1)
    weights=[np.maximum(0,u-np.maximum(g,v)-.15) for u,v in [(r,b),(b,r)]]
    if p['color']=='blue':weights.reverse()
    axis=p['axis']
    def center(w):
        return float(w.sum(axis=axis)@np.linspace(0,1,1024)/max(1.,float(w.sum())))
    pos=[center(w) for w in weights]
    mass=[float(w.mean()) for w in weights]
    valid=min(mass)>=.0015
    return dict(mass=mass,centers=pos,both=valid,color_pass=bool(valid and (pos[0]-pos[1])*p['sign']>.12))

def halves(im,axis):
    # Square zero-context panels without stretching the objects.
    for j in range(2):
        box=(512*j,0,512*(j+1),1024) if axis==0 else (0,512*j,1024,512*(j+1))
        panel=Image.new('RGB',(1024,1024),'white')
        panel.paste(im.crop(box),(256,0) if axis==0 else (0,256))
        yield panel

def main():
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
        labels=[p[k] for p in prompts[:48:2] for k in ('a','b')]
        assert len(set(labels))==48
        names=embeddings(['a picture of a '+k for k in labels])
        vectors=[];extras={}
        def encode(pics):
            return model.encode_image(torch.stack(pics).cuda(),normalize=True).cpu().numpy()
        for start in range(0,len(files),24):
            pics=[];panels=[];keys=[]
            for row,path in zip(rows[start:start+24],files[start:start+24]):
                idx=int(row['key'][:-2]);p=prompts[idx]
                with Image.open(path) as im:
                    assert im.size==(1024,1024)
                    pic=im.convert('RGB');pics.append(prep(pic))
                    if idx>=48:continue
                    k=(row['method'],row['key'])
                    extras[k]=pigments(pic,p)
                    panels.extend(prep(panel) for panel in halves(pic,p['axis']))
                    keys.append(k)
            vectors.extend(encode(pics))
            if keys:
                sims=(encode(panels)@names.T).reshape(-1,2,48)
                for k,q in zip(keys,sims):
                    i=int(k[1][:-2]);a=i-i%2;b=a+1
                    if prompts[i]['sign']>0:a,b=b,a
                    margin=float((q[0,a]-q[0,b])+(q[1,b]-q[1,a]))
                    ok=margin>0;exact=bool(np.argmax(q[0])==a and np.argmax(q[1])==b)
                    extra=extras[k]
                    extra.update(margin=margin,assignment=ok,exact=exact,
                        joint=bool(ok and extra['color_pass']),strict=bool(exact and extra['color_pass']))
    by={(r['method'],r['key']):v for r,v in zip(rows,vectors)}
    out=[]
    for (m,k),vec in by.items():
        idx=int(k[:-2]);sim=text@vec
        row=dict(method=m,key=k,align=float(sim[idx]),rank=int(1+(sim>sim[idx]).sum()),
                 aesthetic=float(head['weight'][0].numpy()@vec+head['bias'][0].item()))
        if k.endswith('0'):row['seed_distance']=1-float(vec@by[m,k[:-1]+'1'])
        if idx<48:
            row.update(extras[m,k]);row['direction']=bool(sim[idx]>sim[idx^1])
            row['pair_rank']=1+int((sim>max(sim[idx],sim[idx^1])).sum())
        out.append(row)
    Path('scores.json').write_text(json.dumps(out)+'\n')
    print(len(out),'scores')
if __name__=='__main__':main()
