"""Exploratory background intervention. Keep the prompt and seed fixed."""
from pathlib import Path
import json,hashlib,shutil,random,subprocess,sys
from analyze import summary
import numpy as np

methods=['foreground','background','permuted']
root=Path('layers')
def permutation():
    order=list(range(96))
    random.Random(37011).shuffle(order)
    return dict(zip(order,order[1:]+order[:1]))

def generate_layers():
    from playwright.sync_api import sync_playwright
    from sample import generate
    plan={p['key']:p['program'] for p in map(json.loads,Path('traces.jsonl').read_text().splitlines()) if p['method']=='frames'}
    assert len(plan)==192
    prompts=json.loads(Path('prompts.json').read_text())
    perm=permutation()
    for m in methods:(root/'out'/m).mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw,(root/'traces.jsonl').open('w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('frame_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate("""()=>{
          const sky={...land,paint(ctx,setting){
            if(window.variant==='foreground'){
              ctx.fillStyle='#e8e8e8';ctx.fillRect(0,0,1024,1024);return;
            }
            return land.paint(ctx,window.variant==='permuted'?window.alternate:setting);
          }};
          Object.assign(runner,frameModel(db,engine,solver,rig,sky));
        }""")
        for i,p in enumerate(prompts):
            for j,seed in enumerate(p['seeds']):
                k=f'{i:02d}-{j}'
                other=f'{perm[i]:02d}-{j}'
                for mode in methods:
                    page.evaluate("([m,v])=>{window.variant=m;window.alternate=v}",[mode,plan[other]['setting']])
                    empty=mode=='background'
                    data,record,_=generate(page,p['text'],seed,'supplied' if empty else 'frames','-' if empty else None)
                    q=record['plan']
                    assert q['setting']==plan[k]['setting']
                    if empty:assert not q['objects']
                    else:assert q['objects']==plan[k]['objects']
                    (root/'out'/mode/(k+'.png')).write_bytes(data)
                    print(json.dumps(dict(method=mode,key=k,sha256=hashlib.sha256(data).hexdigest())),file=log)
            if i%16==0:print(i,flush=True)
        b.close()
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)

def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    src=json.loads((root/'scores.json').read_text())
    original=json.loads(Path('scores.json').read_text())
    rows={(r['method'],r['key']):r for r in src}
    assert len(rows)==768
    for r in original:
        k=r['key']
        if r['method']=='reference':assert rows['reference',k]['rank']==r['rank']
        if r['method']=='frames':rows['frames',k]=r
    details=[]
    for r in map(json.loads,(root/'traces.jsonl').read_text().splitlines()):
        x=rows[r['method'],r['key']]
        details.append({**r,'rank':x['rank'],'align':x['align'],'aesthetic':x['aesthetic']})
    for (m,k),r in rows.items():
        if m=='frames':details.append(dict(method=m,key=k,rank=r['rank'],align=r['align'],aesthetic=r['aesthetic']))
    Path('layer_scores.json').write_text(json.dumps(details,separators=(',',':'))+'\n')

def audit():
    from build import packed
    data=json.loads(Path('layer_scores.json').read_text())
    rows={(r['method'],r['key']):r for r in data}
    assert len(rows)==len(data)==768
    with packed('archive') as a:
        for r in json.load(a.extractfile('scores.json')):
            if r['method']=='frames':
                for name in ('rank','align','aesthetic'):assert rows['frames',r['key']][name]==r[name]
    results={}
    for m in ['frames',*methods]:
        def values(method):
            return np.asarray([[r['rank']==1,r['align'],r['aesthetic']] for (a,k),r in sorted(rows.items()) if a==method])
        v=values(m)
        delta=(v-values('frames')).reshape(96,2,3).mean(1)
        results[m]=dict(correct=int(v[:,0].sum()),align=float(v[:,1].mean()),aesthetic=float(v[:,2].mean()),
            minus_frames=dict(zip(['retrieval','alignment','aesthetic'],map(summary,delta.T))))
    print([(k,v['correct']) for k,v in results.items()])
    Path('layers.json').write_text(json.dumps(dict(mapping=permutation(),results=results),indent=2)+'\n')

if __name__=='__main__':
    if '--render' in sys.argv:generate_layers()
    elif '--score' in sys.argv:score()
    else:audit()
