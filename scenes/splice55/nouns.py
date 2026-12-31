"""Independent zero-shot panel scoring. All methods use the same 80 candidate nouns."""
from PIL import Image
from report import read
import open_clip,torch,json,numpy as np
from pathlib import Path
def main():
    index=read('panel_index')
    rows=index['rows'];labels=index['labels']
    assert len(labels)==80
    net,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    net.eval()
    tokenize=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    with torch.inference_mode():
        query=torch.stack([net.encode_text(tokenize([template.format(name) for name in labels]).cuda(),normalize=True)
                for template in ['a photo of a {}','an illustration of a {}','a {} on a plain background']]).mean(0)
        query=torch.nn.functional.normalize(query,dim=1)
        for m in ['press','rigid','single','blend','straight','splice']:
            for i in range(0,len(rows),32):
                batch=rows[i:i+32]
                ims=[]
                for p in batch:
                    with Image.open(Path('panels',f"{p['key']}_{p['layer']}_{m}.png")) as im:ims.append(prep(im.convert('RGB')))
                Z=net.encode_image(torch.stack(ims).cuda(),normalize=True)
                S=(Z@query.T).cpu().numpy()
                for s,r in zip(S,batch):
                    j=labels.index(r['label'])
                    r[m]=dict(top=labels[s.argmax()],rank=int((s>s[j]).sum()+1),cosine=round(float(s[j]),5))
            print(m,sum(r[m]['rank']==1 for r in rows),sum(r[m]['rank']<=5 for r in rows))
    Path('nouns.json').write_text(json.dumps(index,separators=(',',':'))+'\n')
    print('SUCCESS')
if __name__=='__main__':main()
