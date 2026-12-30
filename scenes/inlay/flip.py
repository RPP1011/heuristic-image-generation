"""Post hoc color-binding experiment. Only the two color words change."""
from pathlib import Path
import sys,json,hashlib,os,shutil
import numpy as np
from PIL import Image
from build import packed
ROOT=Path(__file__).resolve().parent
B=ROOT/'flip'
METHODS=['fusion','wash','inlay','reference']
def select():
    ps=json.loads(Path('prompts.json').read_text())[:48]
    for p in ps:
        p['text']=p['text'].replace('red ','@ ').replace('blue ','red ').replace('@ ','blue ')
        p['color']='blue' if p['color']=='red' else 'red'
        p['seeds']=p['seeds'][:1]
        assert p['text'].split().count('red')==p['text'].split().count('blue')==1
    B.mkdir(exist_ok=True)
    (B/'prompts.json').write_text(json.dumps(ps,indent=1))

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
        page.goto((ROOT/'inlay_studio.html').as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        rows=[]
        for m in METHODS[:-1]:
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


def measure():
    from score import torch,open_clip,halves,pigments
    ps=json.loads((B/'prompts.json').read_text())
    with packed('archive') as f:
        scores={(r['method'],r['key']):r for r in json.load(f.extractfile('scores.json')) if 'exact' in r}
        hashes={k:h for h,k in (l.decode().split() for l in f.extractfile('hashes.txt'))}
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    result=[]
    labels=[p[k] for p in ps[::2] for k in ('a','b')]
    def rb(im,axis):
        a=np.asarray(im,dtype=np.float32)
        return np.array([s.mean() for s in np.split(a[:,:,0]-a[:,:,2],2,axis=1-axis)],float)
    with torch.inference_mode():
        tok=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        nouns=model.encode_text(tok(['a picture of a '+k for k in labels]).cuda(),normalize=True).cpu().numpy()
        for m in METHODS:
            for start in range(0,48,12):
                batch=[];rows=[]
                for p in ps[start:start+12]:
                    i=p['index'];key=f"{i:02d}-0";rel=m+'/'+key+'.png'
                    a=ROOT/'out'/rel;b=B/'out'/rel
                    assert hashlib.sha256(a.read_bytes()).hexdigest()==hashes[rel]
                    old=Image.open(a).convert('RGB');new=Image.open(b).convert('RGB')
                    assert old.size==new.size==(1024,1024)
                    diff=rb(new,p['axis'])-rb(old,p['axis'])
                    if p['sign']>0:diff=diff[::-1]
                    diff*=np.array([1,-1])*(1 if p['color']=='red' else -1)
                    batch.extend(prep(t) for t in halves(new,p['axis']))
                    rows.append(dict(method=m,key=key,text=p['text'],seed=p['seeds'][0],delta=diff.tolist(),
                        hash=hashlib.sha256(b.read_bytes()).hexdigest(),color=pigments(new,p)['color_pass'],
                        previous=scores[m,key]['exact'],previous_color=scores[m,key]['color_pass']))
                y=(model.encode_image(torch.stack(batch).cuda(),normalize=True).cpu().numpy()@nouns.T).argmax(1)
                for r,pair in zip(rows,y.reshape(-1,2)):
                    p=ps[int(r['key'][:2])]
                    if p['sign']>0:pair=pair[::-1]
                    r['labels']=[labels[i] for i in pair]
                    r['exact']=r['labels']==[p['a'],p['b']]
                    result.append(r)
    Path('flip.json').write_text(json.dumps(result,indent=1)+'\n')
    report()

def report():
    rows=json.loads(Path('flip.json').read_text())
    for m in METHODS:
        r=[row for row in rows if row['method']==m]
        assert len(r)==48
        hit=np.array([min(x['delta']) for x in r])
        print(m,'both positive',sum(hit>0),'both above 1',sum(hit>1),'median weaker side',round(np.median(hit),3),
              'exact before/after',sum(x['previous'] for x in r),sum(x['exact'] for x in r),
              'exact twice',sum(x['previous'] and x['exact'] for x in r),
              'exact twice and responsive',sum(x['previous'] and x['exact'] and min(x['delta'])>1 for x in r))
if __name__=='__main__':
    {'select':select,'render':render,'reference':reference,'measure':measure,'report':report}[sys.argv[1]]()
