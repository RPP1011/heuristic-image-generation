"""Separate 12-category check on public PartiPrompts. No training or tuning."""
from pathlib import Path
import hashlib,sys,json,random,os,csv,shutil
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
B=ROOT/'broad'
SHA='fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb'

def select():
    raw=Path('parti.tsv')
    if not raw.exists():
        from urllib.request import urlretrieve
        urlretrieve('https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv',raw)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==SHA
    old={r['row'] for r in json.loads((ROOT.parent/'ink/broad.json').read_text())}
    old.update(r['row'] for r in json.loads((ROOT.parent/'syntax/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'fusion/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'inlay/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'habitat/broad.json').read_text()))
    grouped=defaultdict(list)
    for j,r in enumerate(csv.DictReader(raw.open(),delimiter='\t',quoting=csv.QUOTE_NONE)):
        if j not in old and len(r['Prompt'].strip())<=350:grouped[r['Category']].append((j,r))
    assert len(grouped)==12
    rng=random.Random(813926)
    data=[]
    for label,rows in sorted(grouped.items()):
        for j,r in rng.sample(rows,4):
            data.append(dict(index=len(data),row=j,text=r['Prompt'].strip(),group=label,
                             seeds=[rng.randrange(2**31) for _ in range(2)]))
            print(j,r['Prompt'])
    assert len({r['text'] for r in data})==48
    B.mkdir(exist_ok=True)
    (B/'prompts.json').write_text(json.dumps(data,indent=1))

def reference():
    sys.path.insert(0,str(ROOT.parent/'context'))
    import reference_run
    if not (B/'sprint-weight').exists():(B/'sprint-weight').symlink_to(ROOT/'sprint-weight',target_is_directory=True)
    os.chdir(B)
    reference_run.run()

def render():
    from sample import generate,sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto((ROOT/'gather_studio.html').as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        rows=[]
        for m in ('habitat','gather'):
            dest=B/'out'/m
            dest.mkdir(parents=True,exist_ok=True)
            for p in json.loads((B/'prompts.json').read_text()):
                for j,seed in enumerate(p['seeds']):
                    png,program,_=generate(page,p['text'],seed,m)
                    key=f"{p['index']:02d}-{j}"
                    (dest/(key+'.png')).write_bytes(png)
                    rows.append(dict(method=m,key=key,objects=[o['name'] for o in program['plan']['objects']]))
        b.close()
    (B/'objects.json').write_text(json.dumps(rows))

def score():
    import numpy as np,torch,open_clip
    from PIL import Image
    from urllib.request import urlretrieve
    weights=ROOT/'aesthetic.pth'
    if not weights.exists():
        urlretrieve('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_32_linear.pth',weights)
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f'
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    head=torch.load(weights,weights_only=True,map_location='cpu')
    prompts=json.loads((B/'prompts.json').read_text())
    rows=json.loads((B/'objects.json').read_text())
    rows.extend(dict(method='reference',key=f"{i:02d}-{j}") for i in range(len(prompts)) for j in (0,1))
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        text=model.encode_text(token([p['text'] for p in prompts]).cuda(),normalize=True).cpu().numpy()
        vectors=[]
        for start in range(0,len(rows),48):
            pics=[]
            for r in rows[start:start+48]:
                file=B/'out'/r['method']/(r['key']+'.png')
                r['sha']=hashlib.sha256(file.read_bytes()).hexdigest()
                with Image.open(file) as im:
                    assert im.size==(1024,1024)
                    pics.append(prep(im.convert('RGB')))
            vectors.extend(model.encode_image(torch.stack(pics).cuda(),normalize=True).cpu().numpy())
    for j,(r,v) in enumerate(zip(rows,vectors)):
        i=int(r['key'][:-2])
        sim=text@v
        r.update(row=prompts[i]['row'],category=prompts[i]['group'],seed=prompts[i]['seeds'][j%2],
                 rank=int((sim>sim[i]).sum())+1,align=round(float(sim[i]),6),
                 aesthetic=round(float(head['weight'][0].numpy()@v+head['bias'][0].item()),5),
                 distance=round(1-float(v@vectors[j^1]),6))
    Path('broad.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    report()

def report():
    rows=json.loads(Path('broad.json').read_text())
    for m in ['habitat','gather','reference']:
        x=[r for r in rows if r['method']==m]
        assert len(x)==96 and len({r['row'] for r in x})==48
        assert len({r['key'] for r in x})==96
        print(m,dict(top=sum(r['rank']==1 for r in x),unique=len({r['sha'] for r in x}),
            empty=sum(r.get('objects')==[] for r in x),**{k:round(sum(r[k] for r in x)/96,5)
            for k in ('align','aesthetic','distance')}))
if __name__=='__main__':
    {'select':select,'render':render,'reference':reference,'score':score,'report':report}[sys.argv[1]]()
