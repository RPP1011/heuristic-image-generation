"""Compare the identical scene graph with aligned and deliberately misregistered texture."""
from pathlib import Path
import json,sys,hashlib,shutil
from build import packed

def render(mode):
    from sample import generate,sync_playwright
    dest=Path('out')/mode
    dest.mkdir(parents=True,exist_ok=True)
    files={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('detail_studio.html').resolve().as_uri())
        page.wait_for_function("record && relief.size===160 && !document.getElementById('png').disabled")
        page.select_option('#detailMode',mode)
        for p in json.loads(Path('prompts.json').read_text()):
            for j,seed in enumerate(p['seeds']):
                png,rec,_=generate(page,p['text'],seed,'anchor')
                assert rec['plan']['detail']==dict(mode=mode,amount=1)
                k=f"{p['index']:02d}-{j}"
                (dest/(k+'.png')).write_bytes(png)
                files[k]=hashlib.sha256(png).hexdigest()
            if p['index']%24==0:print(mode,k,flush=True)
        b.close()
    Path(mode+'.json').write_text(json.dumps(files,indent=1)+'\n')
def batch():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:list(ex.map(render,['aligned','shift']))
def score():
    from score import main
    main([dict(method=m,key=k) for m in ['aligned','shift'] for k in json.loads(Path(m+'.json').read_text())],'texture.json')
def report():
    import numpy as np
    from analyze import summary
    with packed('archive') as a:
        rows=json.load(a.extractfile('scores.json'))
    rows+=json.loads(Path('texture.json').read_text())
    fields=['correct','within','align','aesthetic']
    for group in ['all','coco','parti']:
        vals={}
        for m in ['anchor','shift','aligned']:
            s=sorted([r for r in rows if r['method']==m],key=lambda r:r['key'])
            assert len(s)==192
            if group=='coco':s=s[96:]
            if group=='parti':s=s[:96]
            a=np.array([[r['rank']==1,r['within']==1,r['align'],r['aesthetic']] for r in s])
            print(group,m,int(a[:,0].sum()),int(a[:,1].sum()),a.mean(0)[2:].round(5))
            vals[m]=a.reshape(-1,2,len(fields)).mean(1)
        if group=='all':
            for m in ['anchor','shift']:
                print('aligned minus',m,np.round([summary(x,group) for x in (vals['aligned']-vals[m]).T],5))
if __name__=='__main__':{'render':batch,'score':score,'report':report}[sys.argv[1]]()
