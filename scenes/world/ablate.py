"""Exploratory controls on identical content for separating rules and fitted statistics."""
from pathlib import Path
import json,hashlib,shutil,sys,subprocess
import numpy as np
from analyze import summary,read
root=Path('profiles')
conditions=['pooled','swapped','profile_only','constant']
def pool():
    samples=np.array([r[-1] for r in read('statistics')])
    med=np.median(samples,axis=0).round(4).tolist()
    return dict(n=len(samples),luma=med[:3],upper=med[3:6],lower=med[6:9],detail=med[9:])

def render():
    from playwright.sync_api import sync_playwright
    from sample import generate
    original=[r for r in read('interventions') if r['method']=='world']
    lights=read('world_model')['light']
    swapped={'day':'night','night':'day','cloud':'dusk','dusk':'cloud'}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('world_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate("""()=>{
          const run=runner.run;
          runner.run=(...args)=>{
            const plan=run(...args);
            if(window.fixedRules)plan.world.time='day';
            return plan;
          };
        }""")
        for name in conditions:(root/'out'/name).mkdir(exist_ok=True,parents=True)
        with (root/'traces.jsonl').open('w') as f:
            for name in conditions:
                fixed=name in ('profile_only','constant')
                page.evaluate('v=>{window.fixedRules=v}',fixed)
                if name=='profile_only':control=lights
                elif name=='swapped':control={k:lights[swapped[k]] for k in lights}
                else:control=dict.fromkeys(lights,pool())
                page.evaluate('v=>{db.worldFit.light=v}',control)
                for r in original:
                    k=r['key']
                    page.evaluate("v=>document.getElementById('weather').value=v",r['sky'])
                    data,q,_=generate(page,r['text'],r['seed'],'world')
                    w=q['plan']['world']
                    assert w['time']==('day' if fixed else r['sky'])
                    assert w['profile']==control[r['sky']] and w['raster']==r['raster']
                    (root/'out'/name/(k+'.png')).write_bytes(data)
                    print(json.dumps(dict(method=name,key=k,sky=r['sky'],raster=w['raster'],sha256=hashlib.sha256(data).hexdigest())),file=f)
                print(name,flush=True)
        b.close()
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)

def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    scores={(r['method'],r['key']):r for r in json.loads((root/'scores.json').read_text())}
    assert len(scores)==448
    traces=list(map(json.loads,(root/'traces.jsonl').read_text().splitlines()))
    for t in traces:
        m,k=t['method'],t['key']
        assert hashlib.sha256((root/'out'/m/(k+'.png')).read_bytes()).hexdigest()==t['sha256']
        for x in ['rank','margin','align','aesthetic']:t[x]=scores[m,k][x]
    Path('profile_scores.json').write_text(json.dumps(traces,indent=1)+'\n')

def audit():
    data={(r['method'],r['key']):r for r in read('interventions')+read('profile_scores')}
    assert len(data)==384
    out={'pooled':pool(),'results':{}}
    results={}
    for m in ['world','stage']+conditions:
        rows=[r for (name,k),r in sorted(data.items()) if name==m]
        for r in rows:
            baseline=data['world',r['key']]
            assert baseline['raster']==r['raster'] and baseline['sky']==r['sky']
        a=np.asarray([[float(r['margin']>0)+.5*(r['margin']==0),r['margin'],r['rank']==1,r['aesthetic']] for r in rows])
        results[m]=a.reshape(16,4,4).mean(1)
    for i in range(0,32,2):
        for j in (0,1):
            assert data['constant',f'{i:02d}-{j}']['sha256']==data['constant',f'{i+1:02d}-{j}']['sha256']
    fields=['two_way','margin','retrieval','aesthetic']
    for m,a in results.items():
        out['results'][m]=dict(zip(fields,a.mean(0).tolist()))
        if m!='world':out['world_minus_'+m]={f:summary(v) for f,v in zip(fields,(results['world']-a).T)}
    for a,b in [('profile_only','constant'),('pooled','constant'),('pooled','profile_only')]:
        out[a+'_minus_'+b]={f:summary(v) for f,v in zip(fields,(results[a]-results[b]).T)}
    effect=results['world']-results['pooled']-results['profile_only']+results['constant']
    out['interaction']={f:summary(v) for f,v in zip(fields,effect.T)}
    print(out['results'])
    Path('profile_report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--render' in sys.argv:render()
    elif '--score' in sys.argv:score()
    else:audit()
