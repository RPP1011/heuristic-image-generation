"""Extra policy after observing that word changes can perturb placement."""
from pathlib import Path
import sys,json,hashlib,shutil,subprocess
from analyze import summary
import numpy as np
root=Path('factored')
def render():
    from sample import generate
    from playwright.sync_api import sync_playwright
    prompts=json.loads(Path('prompts.json').read_text())
    out=root/'out'/'factored'
    out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw,(root/'traces.jsonl').open('w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('world_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate('db.prompts=[]')
        for i,p in enumerate(prompts):
            for j,seed in enumerate(p['seeds']):
                data,q,ms=generate(page,p['text'],seed,'factored')
                k=f'{i:02d}-{j}'
                (out/(k+'.png')).write_bytes(data)
                plan=q['plan'];w=plan.pop('world')
                sig=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
                print(json.dumps(dict(method='factored',key=k,sha256=hashlib.sha256(data).hexdigest(),
                    seed=seed,raster=w['raster'],content=w['content'],time=w['time'],signature=sig)),file=log)
            if i%16==0:print(i,flush=True)
        b.close()
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)
def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    data={(r['method'],r['key']):r for r in json.loads((root/'scores.json').read_text())}
    assert len(data)==384
    rows=list(map(json.loads,(root/'traces.jsonl').read_text().splitlines()))
    for r in rows:
        k=r['key']
        assert hashlib.sha256((root/'out'/'factored'/(k+'.png')).read_bytes()).hexdigest()==r['sha256']
        r.update(data['factored',k])
    Path('factored_scores.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
def audit():
    from build import packed
    with packed('archive') as a:
        scores={r['key']:r for r in json.load(a.extractfile('scores.json')) if r['method']=='world'}
        hashes={f.removesuffix('.png'):h for h,f in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    prompts=json.loads(Path('prompts.json').read_text())
    rows=json.loads(Path('factored_scores.json').read_text())
    keys=[f'{i:02d}-{j}' for i in range(96) for j in (0,1)]
    assert list(map(lambda r:r['key'],rows))==keys and len(scores)==192
    for k,r in zip(keys,rows):
        assert r['seed']==prompts[int(k[:2])]['seeds'][int(k[-1])]
    matching=[(rows[i+j],rows[i+j+2]) for i in range(0,64,4) for j in (0,1)]
    out={'same_plan':sum(a['signature']==b['signature'] for a,b in matching),
         'same_raster':sum(a['raster']==b['raster'] for a,b in matching),
         'same_content':sum(a['content']==b['content'] for a,b in matching),
         'changed_output':sum(a['sha256']!=b['sha256'] for a,b in matching),
         'unique':len(set(r['sha256'] for r in rows)),'groups':{}}
    def metrics(r,pair):
        v=[int(r['rank']==1),r['align'],r['aesthetic']]
        if pair:v.append(float(r['margin']>0)+.5*float(r['margin']==0))
        return v
    for g,l,h in [('pairs',0,32),('random',32,72),('lighting',72,88),('open',88,96),
                  ('unpaired',32,96),('all',0,96)]:
        sub=rows[2*l:2*h]
        values=np.array([metrics(r,g=='pairs') for r in sub])
        other=np.array([metrics(scores[r['key']],g=='pairs') for r in sub])
        fields=['retrieval','align','aesthetic','two_way']
        out['groups'][g]=dict(n=len(sub),correct=int(values[:,0].sum()),
            same_png=sum(r['sha256']==hashes['world/'+r['key']] for r in sub),
            means=dict(zip(fields,values.mean(0).tolist())),
            minus_world={f:summary(x.reshape(-1,2).mean(1),g) for f,x in zip(fields,(values-other).T)})
    print(out['same_plan'],out['same_raster'],out['groups']['all']['correct'])
    Path('factored_report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    if '--render' in sys.argv:render()
    elif '--score' in sys.argv:score()
    else:audit()
