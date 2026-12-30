"""An independent person-word subset. Run after freezing all five renderers."""
from pathlib import Path
import json,random,zipfile,hashlib,sys,os,subprocess
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'people'
def build():
    os.chdir(ROOT)
    from build import read,engine
    model=read('base')
    model.update(read('words'))
    model['extra']=read('extra')
    model['parts']=json.loads((ROOT/'../assembly/parts.json').read_text())
    model['poses']=json.loads((ROOT/'poses.json').read_text())
    js=engine().replace('function raster(o,plan){','function raster(o,plan){if(o.kind==="actor")return figure(surface(640),o,plan);')
    html=(ROOT/'viewer.html.in').read_text()
    a=html.index('<select id="mode">');b=html.index('</select>',a)
    opts='<select id="mode"><option value="posed">Words and placement</option><option value="words">Words only</option><option value="random">Random pose</option><option value="clay">No actor</option>'
    html=html[:a]+opts+html[b:]
    html=html.replace('Clay studio','Pose studio').replace('Clay <i>','Pose <i>').replace('const engine=clayEngine(bank);','const engine=humanEngine(bank);')
    html=html.replace('!obj||mode===','!obj||obj.kind==="actor"||mode===')
    html=html.replace('A purple pear with a turquoise handle and a smiling face','A man riding a skateboard')
    a=html.index('<p>Try one subject');b=html.index('</p>',a)
    html=html[:a]+'<p>Use a person word, an action and an object. One articulated figure is drawn even for groups. The program lists candidate poses, joint coordinates and matching objects. The outline toggle affects props.'+html[b:]
    html=html.replace('Adapted from Google','COCO train2017 keypoints and boxes, https://cocodataset.org, CC BY 4.0. Adapted from Google')
    html=html.replace('<footer>','<footer>Human poses adapted from <a href="https://cocodataset.org/">COCO</a> train2017 annotations, CC BY 4.0. ')
    html=html.replace('/*ENGINE*/',js+'\n'+(ROOT/'people.js').read_text()).replace('/*BANK*/',json.dumps(model,separators=(',',':')).replace('<',r'\u003c'))
    (DEST/'clay_studio.html').write_text(html)
    (ROOT/'pose_studio.html').write_text(html)
def render():
    from batch import worker
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,['clay','random','words','posed']))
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
        for m in ['clay','random','words','posed','reference']:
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
    assert len(scores)==320
    stats={};raw={}
    for m in ['clay','random','words','posed','reference']:
        s=[q for q in scores if q['method']==m]
        assert [(q['index'],q['seed']) for q in s]==[(i,j) for i in range(32) for j in (0,1)]
        vals=raw[m]={f:np.array([q[f] if f!='correct' else q['rank']==1 for q in s]).reshape(32,2).mean(1)
                     for f in ['align','aesthetic','diversity','correct']}
        stats[m]={k:float(v.mean()) for k,v in vals.items()}
        stats[m]['unique']=len({q['sha256'] for q in s})
        stats[m]['hits']=sum(q['rank']==1 for q in s)
    for m in ['clay','random','words','reference']:
        stats['posed_minus_'+m]={k:summary(v-raw[m][k],'external') for k,v in raw['posed'].items()}
    Path('report.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
def sheet():
    from PIL import Image,ImageDraw,ImageFont
    ps=json.loads(Path('prompts.json').read_text())
    im=Image.new('RGB',(1400,1280),'#fffaf2')
    g=ImageDraw.Draw(im)
    def title(x,y,s,n=16):
        g.text((x,y),s,font=ImageFont.truetype('DejaVuSans.ttf',n),fill='#193c38')
    title(22,12,'COCO person words    /    first eight prompts, first seed',24)
    for i,p in enumerate(ps[:8]):
        l=20+i%2*690;t=60+i//2*300
        title(l,t,p['text'],min(16,int(1010/max(1,len(p['text'])))))
        for j,m in enumerate(['clay','posed','reference']):
            title(l+225*j,t+26,['Sculpted','Pose + prop','SANA-Sprint'][j])
            with Image.open(f"out/{m}/{i:02d}-0.png") as img:
                im.paste(img.convert('RGB').resize((218,218),Image.Resampling.LANCZOS),(l+225*j,t+52))
    title(20,1240,'Sketches adapted from Google Quick, Draw! · CC BY 4.0    /    COCO captions and poses by the dataset contributors',14)
    im.save('comparison.jpg',quality=85)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    os.chdir(DEST)
    dict(build=build,render=render,reference=reference,score=score,report=report,sheet=sheet)[sys.argv[1]]()
