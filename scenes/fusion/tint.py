"""Exploratory follow-up on the same 48 swap prompts, after looking at Fusion's scores."""
from pathlib import Path
import json,hashlib,sys
from build import packed

ORIGINAL='paint+dl*(dl<0?.33+.004*paint:1.21-.0036*paint)+.12*(color[k]-color[3])'
REPLACE='tone(color,rgb,k)'
JS="""
// Move along a constant luma plane to the requested hue, retaining 35% of
// the old color. Limit the hue displacement to keep every channel in gamut.
function tone(color,rgb,k){
  const l=color[3],target=.25*rgb[0]+.60*rgb[1]+.15*rgb[2];
  let gain=1;
  for(const c of rgb){
    const delta=c-target;
    if(delta>0)gain=Math.min(gain,(255-l)/delta);
    if(delta<0)gain=Math.min(gain,l/-delta);
  }
  return .35*color[k]+.65*(l+gain*(rgb[k]-target));
}
"""
def build():
    src=Path('fusion_studio.html').read_text()
    assert src.count(ORIGINAL)==src.count('function photoLayer(')==1
    src=src.replace(ORIGINAL,REPLACE).replace('function photoLayer(',JS+'function photoLayer(')
    src=src.replace('>Fusion</option>','>Luma tint</option>').replace('Fusion applies','Luma tint applies')
    src=src.replace('Fusion <i>studio','Tint <i>studio')
    src=src.replace('record={text,mode,plan,credit}',"record={text,mode,plan,credit,variant:'luma'}")
    Path('tint_studio.html').write_text(src)
    print(hashlib.sha256(src.encode()).hexdigest())

def render():
    from sample import generate,sync_playwright,shutil
    build()
    out=Path('tint');out.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('tint_studio.html').resolve().as_uri())
        page.wait_for_function('record && record.variant==="luma"')
        for p in json.loads(Path('prompts.json').read_text())[:48]:
            for j,seed in enumerate(p['seeds']):
                pic,record,_=generate(page,p['text'],seed,'fusion')
                assert record['variant']=='luma'
                (out/f"{p['index']:02d}-{j}.png").write_bytes(pic)
        b.close()

def score():
    from score import pigments,halves,open_clip,torch,Image
    ps=json.loads(Path('prompts.json').read_text())[:48]
    labels=[p[k] for p in ps[::2] for k in ('a','b')]
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    data=[]
    with torch.inference_mode():
        token=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        nouns=model.encode_text(token(['a picture of a '+k for k in labels]).cuda(),normalize=True).cpu().numpy()
        for start in range(0,48,8):
            pics=[];rows=[]
            for p in ps[start:start+8]:
                for j in (0,1):
                    key=f"{p['index']:02d}-{j}"
                    path=Path('tint')/(key+'.png')
                    im=Image.open(path).convert('RGB')
                    assert im.size==(1024,1024)
                    pics.extend(prep(panel) for panel in halves(im,p['axis']))
                    rows.append(dict(key=key,sha=hashlib.sha256(path.read_bytes()).hexdigest(),**pigments(im,p)))
            sims=model.encode_image(torch.stack(pics).cuda(),normalize=True).cpu().numpy()@nouns.T
            for r,q in zip(rows,sims.reshape(-1,2,48)):
                i=int(r['key'][:-2]);a=i-i%2;b=a+1
                if ps[i]['sign']>0:a,b=b,a
                r['exact']=bool(q[0].argmax()==a and q[1].argmax()==b)
                r['assignment']=bool(q[0,a]-q[0,b]+q[1,b]-q[1,a]>0)
                r['strict']=r['exact'] and r['color_pass']
                data.append(r)
    Path('tint.json').write_text(json.dumps(data,indent=1)+'\n')
    report()

def report():
    from analyze import summary
    import numpy as np
    with packed('archive') as f:
        rows=json.load(f.extractfile('scores.json'))
    test=json.loads(Path('tint.json').read_text())
    for field in ('assignment','exact','color_pass','strict'):
        y=np.array([r[field] for r in test],float)
        print(field,int(sum(y)))
        for mode in ['compose','natural','fusion','reference']:
            old={r['key']:r[field] for r in rows if r['method']==mode and field in r}
            x=np.array([old[r['key']] for r in test],float)
            print(mode,int(sum(x)),np.round(summary((y-x).reshape(48,2).mean(1),'swap'),3))

if __name__=='__main__':
    {'build':build,'render':render,'score':score,'report':report}[sys.argv[1]]()
