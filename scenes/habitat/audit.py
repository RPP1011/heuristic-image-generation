"""Counterfactual background alone, donor distance and post-render grid discontinuity."""
import base64, gzip, hashlib, io, json, shutil, sys
from pathlib import Path
from build import cat,packed
import numpy as np
from PIL import Image

def prompts():
    return json.loads(Path('prompts.json').read_text())[:48]

def donor(ex):
    raw=lambda k:np.frombuffer(base64.b64decode(ex[k]),dtype=np.uint8)
    return raw('palette').reshape(-1,3)[raw('index')].reshape(120,120,3).astype(float)

def seams(pic):
    v=[]
    for a in (pic,pic.transpose(1,0,2)):
        d=np.abs(np.diff(a,axis=0)).mean((1,2))
        v.append(np.mean([d[i-5:i+3].mean() for i in range(24,120,24)]))
    return float(np.mean(v))

def render():
    from playwright.sync_api import sync_playwright
    from sample import generate
    plates=json.loads(gzip.decompress(cat('plates')))
    with packed('archive') as ar:
        bg={(r['method'],r['key']):r['program']['background'] for r in
           map(json.loads,ar.extractfile('traces.jsonl')) if r['method'] in ('patch','habitat')}
    dest=Path('solo')
    dest.mkdir(exist_ok=True)
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('habitat_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate("document.getElementById('solo').checked=true")
        for p in prompts():
            for j,seed in enumerate(p['seeds']):
                key=f"{p['index']:02d}-{j}"
                r=dict(key=key)
                for mode in ['patch','habitat']:
                    png,record,_=generate(page,p['text'],seed,mode)
                    a=record['plan']['background']
                    assert a==dict(bg[mode,key],solo=True)
                    pic=np.asarray(Image.open(io.BytesIO(png)).convert('RGB').resize((120,120),Image.Resampling.BOX),float)
                    if a['flip']:pic=pic[:,::-1]
                    r[mode+'_seam']=round(seams(pic),5)
                r['setting']=a['name']
                r['donor_rms']=[round(float(np.mean((pic-donor(x))**2)**.5),4) for x in plates[a['name']]['examples']]
                r['sha']=hashlib.sha256(png).hexdigest()
                (dest/(key+'.png')).write_bytes(png)
                rows.append(r)
        b.close()
    (dest/'render.json').write_text(json.dumps(rows))

def score():
    import open_clip,torch
    rows=json.loads(Path('solo/render.json').read_text())
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    model.eval()
    with torch.inference_mode():
        nouns=[p['subject'] for p in prompts()[::2]]
        places=[p['place'] for p in prompts()[::2]]
        words=['a picture of a '+k for k in nouns]+['a picture of '+k for k in places]
        text=model.encode_text(token(words).cuda(),normalize=True).cpu().numpy()
        for i in range(0,len(rows),32):
            batch=rows[i:i+32]
            imgs=[prep(Image.open('solo/'+r['key']+'.png').convert('RGB')) for r in batch]
            v=model.encode_image(torch.stack(imgs).cuda(),normalize=True).cpu().numpy()
            for x,r in zip(v,batch):
                r['guess']=[nouns[int((text[:24]@x).argmax())],places[int((text[24:]@x).argmax())]]
    Path('audit.json').write_text(json.dumps(rows,indent=1)+'\n')
    report()

def report():
    rows=json.loads(Path('audit.json').read_text())
    assert [r['key'] for r in rows]==[f'{i:02d}-{j}' for i in range(48) for j in (0,1)]
    with packed('archive') as ar:
        full={r['key']:r['guess'] for r in json.load(ar.extractfile('scores.json')) if r['method']=='habitat' and 'guess' in r}
    for label,pred in [('solo',[r['guess'] for r in rows]),('full',[full[r['key']] for r in rows])]:
        correct=np.array([[p['subject'],p['place']] for p in prompts() for _ in range(2)])==np.array(pred)
        print(label,'subject, scene, both',*correct.sum(0),correct.all(1).sum())
    print('median, minimum closest donor RMS',np.percentile([min(r['donor_rms']) for r in rows],[50,0]))
    print('seam bands, mean absolute step, patch and habitat',*[round(np.mean([r[m+'_seam'] for r in rows]),3) for m in ['patch','habitat']])
    print('unique backdrops',len(set(r['sha'] for r in rows)))
if __name__=='__main__':
    {'render':render,'score':score,'report':report}[sys.argv[1]]()
