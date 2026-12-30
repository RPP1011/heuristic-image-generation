"""A separate random-caption audit. Run after freezing all five renderers."""
from pathlib import Path
import json,random,zipfile,hashlib,sys,os,subprocess
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'external'
def select():
    rng=random.Random(45307168)
    with zipfile.ZipFile(ROOT/'anno.zip') as z:
        choices=json.load(z.open('annotations/captions_val2017.json'))['annotations']
    choices.sort(key=lambda r:r['id'])
    rng.shuffle(choices)
    rows=[];seen=set()
    for c in choices:
        if c['image_id'] in seen:continue
        seen.add(c['image_id'])
        rows.append(dict(index=len(rows),image=c['image_id'],caption=c['id'],text=c['caption'].strip(),
                         seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(rows)==32:break
    raw=json.dumps(rows,indent=2)+'\n'
    f=DEST/'prompts.json'
    if f.exists():assert f.read_text()==raw
    f.write_text(raw)
    print(hashlib.sha256(raw.encode()).hexdigest())
def render():
    from batch import worker
    target=DEST/'clay_studio.html'
    if not target.exists():target.symlink_to(ROOT/'clay_studio.html')
    for m in ['contact','clay']:worker(m)
def reference():
    target=DEST/'sprint-weight'
    if not target.exists():target.symlink_to(ROOT/'sprint-weight',target_is_directory=True)
    subprocess.run([ROOT/'sprint/bin/python',ROOT.parent/'context/reference_run.py'],check=True)
def score():
    import torch,open_clip
    from PIL import Image
    import numpy as np
    ps=json.loads(Path('prompts.json').read_text())
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    assert hashlib.sha256((ROOT/'aesthetic.pth').read_bytes()).hexdigest()=='c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f'
    head=torch.load(ROOT/'aesthetic.pth',weights_only=True,map_location='cpu')
    records=[]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        text=model.encode_text(token([p['text'] for p in ps]).cuda(),normalize=True).cpu().numpy()
        for m in ['contact','clay','reference']:
            features=[];hashes=[]
            for p in ps:
                for j in (0,1):
                    k=f"{p['index']:02d}-{j}"
                    f=Path('out',m,k+'.png')
                    hashes.append(hashlib.sha256(f.read_bytes()).hexdigest())
                    with Image.open(f) as im:
                        assert im.size==(1024,1024)
                        features.append(prep(im.convert('RGB')))
            x=model.encode_image(torch.stack(features).cuda(),normalize=True).cpu().numpy()
            for i,v in enumerate(x):
                sim=text@v
                records.append(dict(index=i//2,seed=i%2,method=m,sha256=hashes[i],rank=1+int((sim>sim[i//2]).sum()),
                    align=float(sim[i//2]),aesthetic=float(head['weight'][0].numpy()@v+head['bias'][0].item()),
                    diversity=1-float(x[i^1]@v)))
    Path('scores.json').write_text(json.dumps(records,indent=1)+'\n')
def report():
    import numpy as np
    from analyze import summary
    scores=json.loads(Path('scores.json').read_text())
    assert len(scores)==192
    stats={};raw={}
    for m in ['contact','clay','reference']:
        s=[q for q in scores if q['method']==m]
        assert [(q['index'],q['seed']) for q in s]==[(i,j) for i in range(32) for j in (0,1)]
        vals=raw[m]={f:np.array([q[f] if f!='correct' else q['rank']==1 for q in s]).reshape(32,2).mean(1)
                     for f in ['align','aesthetic','diversity','correct']}
        stats[m]={k:float(v.mean()) for k,v in vals.items()}
        stats[m]['unique']=len({q['sha256'] for q in s})
        stats[m]['hits']=sum(q['rank']==1 for q in s)
    for m in ['contact','reference']:
        stats['clay_minus_'+m]={k:summary(v-raw[m][k],'external') for k,v in raw['clay'].items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
def sheet():
    from PIL import Image,ImageDraw,ImageFont
    ps=json.loads(Path('prompts.json').read_text())
    im=Image.new('RGB',(1400,1280),'#fffaf2')
    g=ImageDraw.Draw(im)
    def title(x,y,s,n=16):
        g.text((x,y),s,font=ImageFont.truetype('DejaVuSans.ttf',n),fill='#193c38')
    title(22,12,'COCO validation captions    /    first eight prompts, first seed',24)
    for i,p in enumerate(ps[:8]):
        l=20+i%2*690;t=60+i//2*300
        title(l,t,p['text'],min(16,int(1010/max(1,len(p['text'])))))
        for j,m in enumerate(['contact','clay','reference']):
            title(l+225*j,t+26,['Previous','Sculpted','SANA-Sprint'][j])
            with Image.open(f"out/{m}/{i:02d}-0.png") as img:
                im.paste(img.convert('RGB').resize((218,218),Image.Resampling.LANCZOS),(l+225*j,t+52))
    title(20,1240,'Sketches adapted from Google Quick, Draw! · CC BY 4.0    /    COCO captions by the dataset contributors',14)
    im.save('comparison.jpg',quality=85)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    os.chdir(DEST)
    dict(select=select,render=render,reference=reference,score=score,report=report,sheet=sheet)[sys.argv[1]]()
