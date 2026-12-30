"""External evaluation only. No outcome from this program enters a generator."""
from pathlib import Path
from PIL import Image
import numpy as np
import json,gzip,torch,open_clip,hashlib

def main():
    rows=json.loads(Path('isolated.json').read_text())
    names=sorted({r['name'] for r in rows})
    assert len(names)==79 and len(rows)==1185
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    with torch.inference_mode():
        prompts=['a photo of '+x for x in names]
        labels=model.encode_text(token(prompts).cuda(),normalize=True)
        for i in range(0,len(rows),48):
            part=rows[i:i+48]
            imgs=[]
            for r in part:
                p=Path('isolated')/r['file']
                assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
                with Image.open(p) as im:imgs.append(prep(im.convert('RGB')))
            z=model.encode_image(torch.stack(imgs).cuda(),normalize=True)
            for r,sim in zip(part,(z@labels.T).cpu().numpy()):
                j=names.index(r['name'])
                r.update(prediction=names[int(sim.argmax())],rank=int(1+(sim>sim[j]).sum()))
    methods=['tone','nearest','fixed','local','grammar']
    out={};hits={}
    for m in methods:
        subset=[r for r in rows if r['method']==m]
        hits[m]=np.array([int(r['rank']==1) for r in subset]).reshape(79,3)
        out[m]=dict(n=len(subset),top1=int(hits[m].sum()),top5=sum(r['rank']<=5 for r in subset),
                    classes_all_three=int((hits[m].sum(1)==3).sum()),classes_none=int((hits[m].sum(1)==0).sum()))
    rng=np.random.default_rng(291)
    idx=rng.integers(79,size=(10000,79))
    out['delta']={}
    for a,b in [('nearest','tone'),('fixed','nearest'),('local','nearest'),('grammar','nearest'),('grammar','fixed'),('grammar','local')]:
        diff=(hits[a]-hits[b]).mean(1)
        out['delta'][a+'-'+b]=[float(diff.mean()),*np.percentile(diff[idx].mean(1),[2.5,97.5]).tolist()]
    Path('isolated_scores.json.gz').write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    Path('isolated_report.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
