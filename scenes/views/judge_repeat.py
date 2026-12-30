"""External evaluation of retest images against frozen earlier results, with no training."""
from pathlib import Path
import json,hashlib,gzip
import torch,open_clip
import numpy as np
from PIL import Image
from build import packed
from analyze import target,ci

def main():
    with packed('../grounding/archive') as ar:
        scores={(r['method'],r['key']):r['rank'] for r in json.load(ar.extractfile('scores.json'))}
        detected=json.load(ar.extractfile('detections.json'))
    p=json.loads(Path('../grounding/prompts.json').read_text())
    paths=Path('retest')
    detected.update(json.loads((paths/'detections.json').read_text()))
    draws=[json.loads(x) for x in (paths/'draws.jsonl').read_text().splitlines()]
    assert len(draws)==128
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    with torch.inference_mode():
        labels=model.encode_text(token([r['text'] for r in p]).cuda(),normalize=True).cpu().numpy()
        for i in range(0,128,48):
            group=draws[i:i+48];batch=[]
            for r in group:
                f=paths/'out/transfer'/(r['key']+'.png')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
                with Image.open(f) as im:
                    assert im.size==(1024,1024)
                    batch.append(prep(im.convert('RGB')))
            vecs=model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy()
            for r,v in zip(group,vecs):
                sim=labels@v
                scores['transfer',r['key']]=int(1+(sim>sim[int(r['key'][:2])]).sum())
    result={};flags={};retrieval={}
    for m in ('selective','transfer','reference'):
        retrieval[m]=np.array([float(scores[m,r['key']]==1) for r in draws])
        cases=[]
        for i,r in enumerate(draws[:64]):
            boxes=detected[m+'/'+r['key']]
            centers={k:((x+u)/2,(y+v)/2) for k,(s,x,y,u,v) in boxes.items() if s>=.5}
            cases.append(target(p[i//2],centers))
        flags[m]=np.array([float(v=='success') for v in cases])
        result[m]=dict(correct=cases.count('success'),missing=cases.count('missing'),
            reversed=cases.count('reversed'),both_directions=int(flags[m].reshape(16,2,2).prod(1).sum()),
            natural_top1=int(retrieval[m][64:].sum()),top1=int(retrieval[m].sum()))
    for b in ['selective','reference']:
        result['transfer-'+b]=dict(order=ci((flags['transfer']-flags[b]).reshape(16,4).mean(1)),
           caption=ci((retrieval['transfer']-retrieval[b])[64:].reshape(32,2).mean(1)))
    for r in draws:
        r.update(rank=scores['transfer',r['key']],detected=detected['transfer/'+r['key']])
    Path('retest.json.gz').write_bytes(gzip.compress(json.dumps(draws,separators=(',',':')).encode(),mtime=0))
    Path('retest_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
