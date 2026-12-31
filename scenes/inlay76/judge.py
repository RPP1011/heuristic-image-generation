"""Caption matching, aesthetic proxy and diversity. External evaluator only."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from PIL import Image
import torch
import open_clip
import numpy as np


import sys
group=sys.argv[2]
prefix=group+'_'
dest=Path(group)
def read(path):return json.loads(Path(path).read_text())
def write(path,v):Path(path).write_text(json.dumps(v,separators=(',',':'))+'\n')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    prompts=read({'fresh':'holdout.json','focus':'focus.json','natural':'natural.json'}[group])
    rows=[dict(method=m,key=k,sha=v[0]) for m,w in read(prefix+'hashes.json').items() for k,v in sorted(w.items())]
    output=prefix+'scores.json'
    weights=Path('aesthetic.pth')
    if not weights.exists():
        urlretrieve('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_32_linear.pth',weights)
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f'
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    head=torch.load(weights,weights_only=True,map_location='cpu')
    files=[dest/r['method']/(r['key']+'.png') for r in rows]
    assert all(digest(p)==r["sha"] for p,r in zip(files,rows))
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        text=model.encode_text(token([p['text'] for p in prompts]).cuda(),normalize=True).cpu().numpy()
        if group=='natural':
            nouns=sorted({n for q in prompts for n in q['nouns']})
            vocab=model.encode_text(token(['a picture of a '+n for n in nouns]).cuda(),normalize=True).cpu().numpy()
        crops=[]
        vectors=[]
        for start in range(0,len(files),32):
            pics=[];regions=[]
            for offset,path in enumerate(files[start:start+32]):
                with Image.open(path) as im:
                    assert im.size==(1024,1024)
                    rgb=im.convert('RGB');pics.append(prep(rgb))
                    if group=='natural':
                        idx=int(rows[start+offset]['key'][:2])
                        d=prompts[idx]['direction']
                        a,b=[(0,0,512,1024),(512,0,1024,1024)] if d in ('left','right') else [(0,0,1024,512),(0,512,1024,1024)]
                        for box in ([b,a] if d in ('right','bottom') else [a,b]):
                            crop=rgb.crop(box)
                            plate=Image.new('RGB',(1024,1024),(200,200,200))
                            plate.paste(crop,((1024-crop.width)//2,(1024-crop.height)//2))
                            regions.append(prep(plate))
            if regions:crops.extend(model.encode_image(torch.stack(regions).cuda(),normalize=True).cpu().numpy().reshape(len(pics),2,-1))
            vectors.extend(model.encode_image(torch.stack(pics).cuda(),normalize=True).cpu().numpy())
    by={(r['method'],r['key']):v for r,v in zip(rows,vectors)}
    out=[]
    for (m,k),vec in by.items():
        idx=int(k[:-2]);sim=text@vec
        row=dict(method=m,key=k,align=float(sim[idx]),rank=int(1+(sim>sim[idx]).sum()),
                 aesthetic=float(head['weight'][0].numpy()@vec+head['bias'][0].item()))
        if k.endswith('0'):row['seed_distance']=1-float(vec@by[m,k[:-1]+'1'])
        start,end=(0,48) if idx<48 else (48,96)
        if group!='fresh':start,end=0,len(prompts)
        row['within']=1+int((sim[start:end]>sim[idx]).sum())
        if group=='natural':
            local=crops[len(out)]@vocab.T
            a,b=[nouns.index(t) for t in prompts[idx]['nouns']]
            row['crop_guess']=[nouns[v] for v in local.argmax(1)]
            row['pair_margins']=[float(local[0,a]-local[0,b]),float(local[1,b]-local[1,a])]
            row['noun_ranks']=[int(1+(u>u[i]).sum()) for u,i in zip(local,(a,b))]
        row['margin']=float(sim[idx]-np.max(np.delete(sim,idx)))
        out.append(row)
    Path(output).write_text(json.dumps(out)+'\n')
    print(len(out),'scores')

def detect():
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    if group=='fresh':
        targets={i:list(p['wanted'].values()) for i,p in read('fresh_targets.json').items()}
    else:
        targets={f"{p['index']:02d}":p['pair'] for p in read(group+'.json')}
    jobs=[(m+'/'+k,h) for m,items in read(prefix+'hashes.json').items() for k,(h,_) in sorted(items.items()) if k[:2] in targets]
    prep=w.transforms()
    boxes={}
    with torch.inference_mode():
        for start in range(0,len(jobs),2):
            batch=jobs[start:start+2]
            images=[]
            for key,h in batch:
                path=dest/(key+'.png')
                assert digest(path)==h
                with Image.open(path) as im:images.append(prep(im.convert('RGB')).cuda())
            for (key,_),pred in zip(batch,model(images)):
                wanted=targets[key.split('/')[1][:2]]
                row=boxes[key]={name:[0.,[]] for name in wanted}
                for idx,s,b in zip(pred['labels'].tolist(),pred['scores'].tolist(),pred['boxes'].tolist()):
                    name=w.meta['categories'][idx]
                    if name in row and s>row[name][0]:row[name]=[s,b]
            if start%100==0:print(group,start,len(jobs),flush=True)
    write(prefix+'boxes.json',boxes)
    if group=='fresh':write('fresh_presence.json',{k:{c:s for c,(s,_) in v.items()} for k,v in boxes.items()})
if __name__=='__main__':
    if sys.argv[1]=='clip':main()
    else:detect()
