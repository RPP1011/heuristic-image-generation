"""Post hoc prompt diagnostic. Hold scene generation and lighting fixed."""
import json,sys,shutil,hashlib
from pathlib import Path
import numpy as np

def read(f):return json.loads(Path(f+'.json').read_text())
def render():
    from sample import generate,sync_playwright
    dest=Path('out/literal')
    dest.mkdir(parents=True,exist_ok=True)
    files={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('detail_studio.html').resolve().as_uri())
        page.wait_for_function("record && relief.size===160 && !document.getElementById('png').disabled")
        page.check('#literal')
        for p in read('prompts'):
            for j,seed in enumerate(p['seeds']):
                png,rec,_=generate(page,p['text'],seed,'anchor')
                assert rec['plan']['literal'] and rec['plan']['detail']==dict(mode='aligned',amount=1)
                k=f"{p['index']:02d}-{j}"
                (dest/(k+'.png')).write_bytes(png)
                files[k]=dict(sha=hashlib.sha256(png).hexdigest(),
                              subjects=[[o['term'],o['name']] for o in rec['plan']['objects']])
            if p['index']%24==0:print(k,flush=True)
        b.close()
    Path('subjects.json').write_text(json.dumps(files,indent=1)+'\n')
def score():
    from score import main
    main([dict(method='literal',key=k) for k in read('subjects')],'literal.json')
def report():
    from analyze import summary
    a=read('aligned')
    b=read('subjects')
    assert len(a)==len(b)==192
    changed=[k for k in a if a[k]!=b[k]['sha']]
    print(len(changed),'changed images from',len(set(k[:2] for k in changed)),'prompts')
    print('alignment, top one, aesthetic')
    def extract(rows):
        return np.array([[r['align'],r['rank']==1,r['aesthetic']] for r in sorted(rows,key=lambda r:r['key'])])
    x=extract(read('literal'))
    y=extract([r for r in read('texture') if r['method']=='aligned'])
    for z in [x[:96],x[96:],x]:
        print(int(z[:,1].sum()),z.mean(0).round(5))
    print('literal minus aligned',np.round([summary(t,'all') for t in (x-y).reshape(96,2,3).mean(1).T],5))
if __name__=='__main__':{'render':render,'score':score,'report':report}[sys.argv[1]]()
