"""Post hoc control for the darker outlines in the full-line condition.
Rerender the same 345 objects, retaining only ink near the external background.
"""
from pathlib import Path
import json,sys,hashlib,shutil,base64
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import isolated

def worker(rank):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('test_border.html').resolve().as_uri())
        rows=json.loads(Path('isolated.json').read_text())
        for r in rows[rank::6]:
            idx,faces,data=page.evaluate(isolated.DRAW,[r['name'],r['index'],'detail'])
            assert idx==r['source'] and faces==r['faces']
            (Path('isolated')/f"{r['i']}-rim.png").write_bytes(base64.b64decode(data))
        b.close()

def render():
    # approx. one pen width from the background. Include diagonals.
    src=Path('ink_studio.html').read_text()
    before='  const rgb=p.outline?[255,248,233]'
    assert src.count(before)==1
    js="""  const band=new Uint8Array(mark.length);
    for(let i=0;i<mark.length;i++){
      if(mark[i]!==1)continue;
      for(let k=0;k<24;k++){
        const a=k*Math.PI/12;
        const step=Math.round(20*Math.cos(a))+w*Math.round(20*Math.sin(a));
        if(mark[i+step]===2){band[i]=1;break}
      }
    }
"""
    assert src.count('rim||(detail&&mark[i])')==1
    Path('test_border.html').write_text(src.replace(before,js+before).replace('rim||(detail&&mark[i])','rim||band[i]'))
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(worker,range(6)))
    print('rendered 345')

def score():
    import open_clip,torch
    from PIL import Image
    rows=json.loads(Path('isolated.json').read_text())
    net,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    net.eval()
    out=[]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        texts=token(['a drawing of a '+r['name'] for r in rows])
        labels=torch.cat([net.encode_text(x.cuda(),normalize=True) for x in texts.split(64)])
        for pos in range(0,len(rows),48):
            batch=rows[pos:pos+48]
            files=[Path('isolated')/f"{r['i']}-rim.png" for r in batch]
            images=[]
            for file in files:
                with Image.open(file) as im:
                    assert im.size==(1024,1024)
                    images.append(prep(im.convert('RGB')))
            sim=(net.encode_image(torch.stack(images).cuda(),normalize=True)@labels.T).cpu().numpy()
            for r,v,file in zip(batch,sim,files):
                out.append(dict(name=r['name'],rank=1+int((v>v[r['i']]).sum()),
                    hash=hashlib.sha256(file.read_bytes()).hexdigest()))
    Path('border.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    report()

def report():
    rows=json.loads(Path('isolated.json').read_text())
    rim=json.loads(Path('border.json').read_text())
    assert len(rim)==len(rows)==345 and all(a['name']==b['name'] for a,b in zip(rows,rim))
    x=np.array([int(r['rank']==1) for r in rim])
    y=np.array([int(r['detail']['rank']==1) for r in rows])
    delta=np.random.default_rng(12531).choice(y-x,(10000,len(rows))).mean(1)
    print('rim',x.sum(),'detail',y.sum(),'gained',sum(y>x),'lost',sum(y<x),
          '95% bootstrap',np.percentile(delta,[2.5,97.5]))
if __name__=='__main__':
    {'render':render,'score':score,'report':report}[sys.argv[1]]()
