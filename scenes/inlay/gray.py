"""Separate grayscale diagnostic. Do original colors help or confuse the panel evaluator?"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from PIL import Image
from build import packed

def measure():
    from attribution import METHODS
    from score import torch,open_clip,halves
    with packed('archive') as f:
        hashes={k:h for h,k in (l.decode().split() for l in f.extractfile('hashes.txt'))}
    ps=json.loads(Path('prompts.json').read_text())[:48]
    labels=[p[k] for p in ps[::2] for k in ('a','b')]
    rows=json.loads(Path('attribution.json').read_text())
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    result=[]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        vectors=model.encode_text(token(['a picture of a '+k for k in labels]).cuda(),normalize=True).cpu().numpy()
        for method in METHODS:
            index={(r['key'],r['side']):r for r in rows if r['method']==method}
            for start in range(0,48,8):
                batch=[];keys=[]
                for p in ps[start:start+8]:
                    for j in (0,1):
                        key=f"{p['index']:02d}-{j}"
                        rel=method+'/'+key+'.png'
                        path=Path('out')/rel
                        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[rel]
                        pic=Image.open(path).convert('RGB').convert('L').convert('RGB')
                        for side,tile in enumerate(halves(pic,p['axis'])):
                            batch.append(prep(tile));keys.append((key,side))
                outputs=model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy()
                for k,guess in zip(keys,(outputs@vectors.T).argmax(1)):
                    src=index[k]
                    result.append(dict(method=method,key=k[0],side=k[1],noun=src['noun'],gray=labels[guess],color=src['prediction']))
    Path('gray.json').write_text(json.dumps(result,separators=(',',':'))+'\n')

def report():
    from analyze import summary,METHODS
    rows=json.loads(Path('gray.json').read_text())
    table={}
    for m in METHODS:
        data=[r for r in rows if r['method']==m]
        assert len(data)==192
        def hits(name):
            return np.array([r[name]==r['noun'] for r in data],dtype=float).reshape(48,2,2)
        a,b=hits('color'),hits('gray')
        table[m]=dict(color=a,gray=b)
        print(m,int(a.sum()),int(b.sum()),'pair',int(a.all(2).sum()),int(b.all(2).sum()),
              'grayscale change',np.round(summary((b-a).mean((1,2)),'swap'),4))
    for x,y in [('inlay','fusion'),('inlay','wash'),('grain','natural'),('inlay','grain')]:
        for c in ['color','gray']:
            diff=table[x][c]-table[y][c]
            print(x,y,c,np.round(summary(diff.mean((1,2)),'swap'),4))
if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    report()
