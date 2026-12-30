"""Additional paired test of isolated objects with a known class and camera.
No caption parsing. Render one fixed exemplar per class before scoring.
"""
import sys,json,hashlib,base64,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

MODES=['flat','detail']
FOLDER=Path('isolated')
DRAW="""([name,index,mode])=>{
    const f=bank.atlas[name][index];
    const obj={name,key:27,kind:'drawing',ops:[],xy:[512,512],center:[0,0],scale:3.32,
        lines:f.lines.map(path=>path.map(([x,y])=>[x-128,y-128])),ink:'#329895'};
    const c=engine.draw({objects:[obj],width:5.8,light:225,depth:1,shade:true,mode});
    return [f.id,f.faces,c.toDataURL('image/png').split(',')[1]];
}"""

def worker(rank):
    from playwright.sync_api import sync_playwright
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('ink_studio.html').resolve().as_uri())
        names=page.evaluate('Object.keys(bank.atlas).sort()')
        assert len(names)==345
        for i in range(rank,len(names),6):
            name=names[i]
            index=hashlib.sha256(name.encode()).digest()[0]%4
            r=dict(i=i,name=name,index=index)
            for m in MODES:
                source,faces,data=page.evaluate(DRAW,[name,index,m])
                raw=base64.b64decode(data)
                r.update(source=source,faces=faces)
                r[m]=dict(hash=hashlib.sha256(raw).hexdigest())
                (FOLDER/f'{i}-{m}.png').write_bytes(raw)
            rows.append(r)
        b.close()
    return rows

def render():
    FOLDER.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=sorted(sum(pool.map(worker,range(6)),[]),key=lambda r:r['i'])
    assert len(rows)==345
    (FOLDER/'manifest.json').write_text(json.dumps(rows))
    print('rendered',len(rows))

def score():
    import open_clip,torch
    from PIL import Image
    rows=json.loads((FOLDER/'manifest.json').read_text())
    net,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    net.eval()
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        texts=token(['a drawing of a '+r['name'] for r in rows])
        labels=torch.cat([net.encode_text(x.cuda(),normalize=True) for x in texts.split(64)])
        for m in MODES:
            for pos in range(0,len(rows),48):
                batch=rows[pos:pos+48]
                images=[]
                for r in batch:
                    f=FOLDER/str(f"{r['i']}-{m}.png")
                    assert hashlib.sha256(f.read_bytes()).hexdigest()==r[m]['hash']
                    with Image.open(f) as im:
                        assert im.size==(1024,1024)
                        images.append(prep(im.convert('RGB')))
                sim=(net.encode_image(torch.stack(images).cuda(),normalize=True)@labels.T).cpu().numpy()
                for r,v in zip(batch,sim):
                    r[m].update(rank=1+int((v>v[r['i']]).sum()),guess=rows[int(np.argmax(v))]['name'])
    Path('isolated.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    report()

def report():
    rows=json.loads(Path('isolated.json').read_text())
    assert len({r['name'] for r in rows})==345
    x,y=(np.array([int(r[m]['rank']==1) for r in rows]) for m in MODES)
    delta=np.random.default_rng(12531).choice(y-x,(10000,len(rows))).mean(1)
    print('flat',x.sum(),'detail',y.sum(),'gained',sum(y>x),'lost',sum(y<x),
          '95% bootstrap',np.percentile(delta,[2.5,97.5]))
    for r in rows:
        if r['name'] in ('umbrella','baseball bat','tennis racquet','skateboard','bicycle','bench'):
            print(r['name'],r['flat']['rank'],r['detail']['rank'])
if __name__=='__main__':
    {'render':render,'score':score,'report':report}[sys.argv[1]]()
