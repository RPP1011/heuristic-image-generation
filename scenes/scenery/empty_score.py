"""OpenCLIP retrieval for the same scenery with the foreground disabled."""
import json
from pathlib import Path
from PIL import Image
import torch,open_clip
def main():
    rows=json.loads(Path('empty.json').read_text())
    prompts=json.loads(Path('prompts.json').read_text())
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    with torch.inference_mode():
        text=model.encode_text(token([p['text'] for p in prompts]).cuda(),normalize=True).cpu().numpy()
        for i in range(0,len(rows),48):
            batch=rows[i:i+48]
            pics=[]
            for r in batch:
                with Image.open('empty/'+r['key']+'.png') as im:pics.append(prep(im.convert('RGB')))
            feat=model.encode_image(torch.stack(pics).cuda(),normalize=True).cpu().numpy()
            for r,vec in zip(batch,feat):
                j=int(r['key'][:2])
                sim=text@vec
                r.update(align=float(sim[j]),rank=int(1+(sim>sim[j]).sum()))
                if j<32:r.update(margin=float(sim[j]-sim[j^1]))
    Path('empty.json').write_text(json.dumps(rows)+'\n')
if __name__=='__main__':main()
