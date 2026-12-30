"""Exploratory intervention after finding layout drift on same-seed color pairs."""
from pathlib import Path
import json,hashlib,sys,shutil,subprocess
from analyze import summary,read
import numpy as np
from build import packed
root=Path('stable')
def render():
    from playwright.sync_api import sync_playwright
    from sample import generate
    prompts=read('prompts')
    dest=root/'out'/'stable'
    dest.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw,(root/'traces.jsonl').open('w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('relief_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate('db.prompts=[]')
        for i in range(0,32,2):
            for j,seed in enumerate(prompts[i]['seeds']):
                for t in (i,i+1):
                    caption=prompts[t]['text']
                    data,q,_=generate(page,caption,seed,'stable')
                    plan=q['plan'];binding=plan.get('colorBinding')
                    assert binding and binding['color'] in caption,(caption,binding)
                    obj=plan['objects'][binding['index']]
                    assert obj.pop('color')==binding.pop('color')
                    plan['world'].pop('raster')
                    for v in plan['finish']['layers'].values():v.pop('lightMAE',None)
                    if t==i:original=plan
                    assert original==plan,(t,[k for k in plan if plan[k]!=original[k]])
                    k=f'{t:02d}-{j}'
                    (dest/(k+'.png')).write_bytes(data)
                    digest=lambda s:hashlib.sha256(s).hexdigest()
                    print(json.dumps(dict(method='stable',key=k,seed=seed,base=binding['content'],
                        plan_hash=digest(json.dumps(plan,sort_keys=True).encode()),sha256=digest(data))),file=log)
            print(i,flush=True)
        b.close()
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)
def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    rows={(r['method'],r['key']):r for r in json.loads((root/'scores.json').read_text())}
    assert len(rows)==256
    traces=list(map(json.loads,(root/'traces.jsonl').read_text().splitlines()))
    for t in traces:
        m,k=t['method'],t['key']
        assert hashlib.sha256((root/'out'/m/(k+'.png')).read_bytes()).hexdigest()==t['sha256']
        r=rows[m,k]
        for name in ['rank','margin','align','aesthetic']:t[name]=r[name]
    Path('stable_scores.json').write_text(json.dumps(traces,indent=1)+'\n')

def audit():
    rows=read('stable_scores')
    assert len(rows)==64
    with packed('archive') as a:
        scores=[v for v in json.load(a.extractfile('scores.json')) if v['method']=='joint' and int(v['key'][:2])<32]
    out={};hits={}
    for m,group in [('joint',scores),('stable',rows)]:
        ordered=sorted(group,key=lambda x:x['key'])
        assert [x['key'] for x in ordered]==[f'{i:02d}-{s}' for i in range(32) for s in (0,1)]
        v=np.array([r['margin'] for r in ordered]).reshape(16,2,2)
        hits[m]=((v>0)+.5*(v==0)).mean((1,2))
        out[m]=dict(top1=sum(r['rank']==1 for r in ordered),choice=summary(hits[m]),
            both=int(np.all(v>0,axis=1).sum()),aesthetic=np.mean([r['aesthetic'] for r in ordered]))
        if m=='stable':
            for j in range(64):
                if j%4<2:
                    for k in ['seed','base','plan_hash']:assert ordered[j][k]==ordered[j+2][k]
                    assert ordered[j]['sha256']!=ordered[j+2]['sha256']
    out['stable_minus_joint']=summary(hits['stable']-hits['joint'])
    print(out)
    Path('stable_report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--render' in sys.argv:render()
    elif '--score' in sys.argv:score()
    else:audit()
