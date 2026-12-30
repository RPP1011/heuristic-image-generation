"""Remove learned associations. Retain the very same anchor lists and direct matches."""
from pathlib import Path
import json,sys,hashlib,shutil
import numpy as np
from build import packed

def data():
    return {'coco':json.loads(Path('prompts.json').read_text())[48:],
            'parti':json.loads(Path('broad/prompts.json').read_text())}

def render():
    from fit import ANCHORS,IGNORE
    from sample import generate,sync_playwright
    dest=Path('anchor')
    dest.mkdir(exist_ok=True)
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('habitat_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        # Keep the renderer, direct-name bonus and random fallback fixed.
        page.evaluate("""anchors=>{
          for(const [k,f] of Object.entries(bank.places)){
            f.tokens=Object.fromEntries(anchors[k].map(w=>[w,1]));
          }
        }""",{k:[w for w in v if w not in IGNORE] for k,v in ANCHORS.items()})
        for group,ps in data().items():
            for p in ps:
                for j,seed in enumerate(p['seeds']):
                    png,rec,_=generate(page,p['text'],seed,'habitat')
                    k=f"{p['index']:02d}-{j}"
                    (dest/f'{group}-{k}.png').write_bytes(png)
                    bg=rec['plan']['background']
                    rows.append(dict(group=group,key=k,setting=bg['name'],fallback=bg['fallback'],
                                     sha=hashlib.sha256(png).hexdigest()))
        b.close()
    (dest/'rows.json').write_text(json.dumps(rows))

def score():
    import open_clip,torch
    from PIL import Image
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    model.eval()
    rows=json.loads(Path('anchor/rows.json').read_text())
    with packed('archive') as a:
        known={('coco',k[8:-4]):h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt')) if k.startswith('habitat/')}
    known.update({('parti',r['key']):r['sha'] for r in json.loads(Path('broad.json').read_text()) if r['method']=='habitat'})
    with torch.inference_mode():
        text=model.encode_text(token([p['text'] for ps in data().values() for p in ps]).cuda(),normalize=True).cpu().numpy()
        for m in ['anchor','habitat']:
            for i in range(0,len(rows),32):
                batch=rows[i:i+32]
                ims=[]
                for r in batch:
                    g,k=r['group'],r['key']
                    path=Path('anchor')/f'{g}-{k}.png' if m=='anchor' else (Path('broad') if g=='parti' else Path('.'))/'out'/'habitat'/(k+'.png')
                    h=hashlib.sha256(path.read_bytes()).hexdigest()
                    assert h==(r['sha'] if m=='anchor' else known[g,k])
                    r['changed']=r['sha']!=known[g,k]
                    ims.append(prep(Image.open(path).convert('RGB')))
                v=model.encode_image(torch.stack(ims).cuda(),normalize=True).cpu().numpy()
                for j,(x,r) in enumerate(zip(v,batch)):
                    sim=text@x;t=sim[(i+j)//2]
                    r[m]=[round(float(t),7),int((sim>t).sum())+1]
    Path('cues.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    report()

def report():
    rows=json.loads(Path('cues.json').read_text())
    assert len({(r['group'],r['key']) for r in rows})==len(rows)==192
    for group in ['coco','parti']:
        s=[r for r in rows if r['group']==group]
        assert len(s)==96
        print(group,'fallback, changed',sum(r['fallback'] for r in s),sum(r['changed'] for r in s))
        a,b=[np.array([r[m] for r in s]) for m in ('anchor','habitat')]
        delta=(b[:,0]-a[:,0]).reshape(48,2).mean(1)
        rng=np.random.default_rng(4033)
        draws=rng.choice(delta,(10000,48)).mean(1)
        print('anchor vs learned top1',*(sum(x[:,1]==1) for x in (a,b)),
              'mean align delta and interval',round(delta.mean(),5),np.percentile(draws,[2.5,97.5]))
if __name__=='__main__':
    {'render':render,'score':score,'report':report}[sys.argv[1]]()
