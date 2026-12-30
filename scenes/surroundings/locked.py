"""Textual changes to the environment while the object planner reads only the subject."""
from pathlib import Path
import json,hashlib,sys,shutil,subprocess
from analyze import summary
import numpy as np
root=Path('locked')
modes=['fitted','directed']
def render():
    from playwright.sync_api import sync_playwright
    from sample import generate
    prompts=json.loads(Path('prompts.json').read_text())
    for m in modes:(root/'out'/m).mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw,(root/'traces.jsonl').open('w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('surface_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate('db.prompts=[]')
        for i in range(0,32,2):
            p=prompts[i]
            text=p['subject']+'.'
            for j,seed in enumerate(p['seeds']):
                original=None
                for m in modes:
                    for t in (i,i+1):
                        caption=prompts[t]['text']
                        page.evaluate("v=>document.getElementById('scene').value=v",caption)
                        data,q,_=generate(page,text,seed,m)
                        plan=q['plan'];w=plan.pop('world');s=plan.pop('surfaces')
                        assert s['caption']==caption
                        if original is not None:assert plan==original and w['raster']==fp
                        else:original=plan;fp=w['raster']
                        k=f'{t:02d}-{j}'
                        (root/'out'/m/(k+'.png')).write_bytes(data)
                        print(json.dumps(dict(method=m,key=k,base=s['floor'],back=s['back'],pattern=s['pattern'],
                            text=text,seed=seed,raster=fp,sha256=hashlib.sha256(data).hexdigest())),file=log)
            print(i,flush=True)
        b.close()
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)

def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    rows={(r['method'],r['key']):r for r in json.loads((root/'scores.json').read_text())}
    assert len(rows)==320
    traces=list(map(json.loads,(root/'traces.jsonl').read_text().splitlines()))
    for t in traces:
        m,k=t['method'],t['key']
        assert hashlib.sha256((root/'out'/m/(k+'.png')).read_bytes()).hexdigest()==t['sha256']
        r=rows[m,k]
        for name in ['rank','margin','align','aesthetic']:t[name]=r[name]
    Path('locked_scores.json').write_text(json.dumps(traces,indent=1)+'\n')

def audit():
    rows={(r['method'],r['key']):r for r in json.loads(Path('locked_scores.json').read_text())}
    assert len(rows)==128
    for a in range(0,32,2):
        for j in (0,1):
            group=[rows[m,f'{i:02d}-{j}'] for m in modes for i in [a,a+1]]
            for k in ['raster','seed','text']:assert len({r[k] for r in group})==1
    out={};hits={}
    for m in modes:
        ordered=[r for (name,k),r in sorted(rows.items()) if name==m]
        v=np.array([r['margin'] for r in ordered]).reshape(16,2,2)
        hit=(v>0)+.5*(v==0)
        hits[m]=hit.mean((1,2))
        out[m]=dict(top1=sum(r['rank']==1 for r in ordered),choice=summary(hits[m]),
            both=int(np.all(v>0,axis=1).sum()),
            changed=sum(ordered[i]['sha256']!=ordered[i+2]['sha256'] for i in range(64) if i%4<2))
    out['directed_minus_fitted']=summary(hits['directed']-hits['fitted'])
    print(out)
    Path('locked_report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--render' in sys.argv:render()
    elif '--score' in sys.argv:score()
    else:audit()
