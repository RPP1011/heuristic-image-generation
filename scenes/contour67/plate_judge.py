"""Post-hoc zero-shot audit only. No selection or feedback to the generator."""
import torch,open_clip,hashlib,json
from PIL import Image
from pathlib import Path
items=json.loads(Path('plates.json').read_text())
names=sorted(set(r['kind'] for r in items.values()))
jobs=[(k,v,t) for k,v in items.items() for t in ('ink','mask')]
name='ViT-B-32-quickgelu'
model,_,prep=open_clip.create_model_and_transforms(name,pretrained='openai',device='cuda')
model.eval()
with torch.inference_mode():
    tokens=open_clip.get_tokenizer(name)(['a drawing of a '+c for c in names]).cuda()
    text=model.encode_text(tokens,normalize=True)
    for j in range(0,len(jobs),32):
        batch=jobs[j:j+32]
        pics=[]
        for k,v,t in batch:
            f=Path('plates',k+'-'+t+'.png')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==v[t]
            with Image.open(f) as im:pics.append(prep(im.convert('RGB')))
        sim=(model.encode_image(torch.stack(pics).cuda(),normalize=True)@text.T).cpu().numpy()
        for (_,r,t),s in zip(batch,sim):
            r[t+'_rank']=1+int((s>s[names.index(r['kind'])]).sum())
            r[t+'_guess']=names[int(s.argmax())]
        if j%512==0:print(j,flush=True)
Path('plate_scores.json').write_text(json.dumps(items,sort_keys=True,separators=(',',':'))+'\n')
print('AUDITED')
