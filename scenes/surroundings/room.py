"""Post hoc control. Preserve the existing window when 'wall' is an inferred label."""
import hashlib,json,sys,shutil,subprocess
from pathlib import Path
from build import packed
from analyze import summary
import numpy as np

root=Path('rooms')
def render():
    from playwright.sync_api import sync_playwright
    from sample import generate
    out=root/'out'/'rooms'
    out.mkdir(exist_ok=True,parents=True)
    prompts=json.loads(Path('prompts.json').read_text())
    with packed('archive') as ar:
        plans={r['key']:r['program'] for r in map(json.loads,ar.extractfile('traces.jsonl')) if r['method']=='directed'}
    with sync_playwright() as pw,(root/'traces.jsonl').open('w') as log:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('surface_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.evaluate('db.prompts=[]')
        for i,p in enumerate(prompts):
            for j,seed in enumerate(p['seeds']):
                k=f'{i:02d}-{j}'
                prev=plans[k]
                s=prev['surfaces']
                change=s['back']=='wall' and s['literal'].get('back')!='wall'
                path=out/(k+'.png')
                if change:
                    image,record,_=generate(page,p['text'],seed,'rooms')
                    q=record['plan']
                    assert q['world']==prev['world'] and q['objects']==prev['objects']
                    assert q['surfaces']['preserve']
                    path.write_bytes(image)
                else:
                    shutil.copy(Path('out/directed')/path.name,path)
                print(json.dumps(dict(method='rooms',key=k,change=change,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())),file=log)
        b.close()
    shutil.copy('prompts.json',root/'prompts.json')
    ref=root/'out'/'reference'
    if not ref.exists():ref.symlink_to('../../out/reference',target_is_directory=True)

def score():
    subprocess.run([str(Path('sprint/bin/python').absolute()),'../../relations/score.py'],cwd=root,check=True)
    scores={r['key']:r for r in json.loads((root/'scores.json').read_text()) if r['method']=='rooms'}
    assert len(scores)==192
    rows=list(map(json.loads,(root/'traces.jsonl').read_text().splitlines()))
    for r in rows:
        k=r['key']
        assert hashlib.sha256((root/'out'/'rooms'/(k+'.png')).read_bytes()).hexdigest()==r['sha256']
        r.update(scores[k])
    Path('room_scores.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')

def audit():
    rows=json.loads(Path('room_scores.json').read_text())
    with packed('archive') as ar:
        data=json.load(ar.extractfile('scores.json'))
        hashes={f:v for v,f in (line.decode().split() for line in ar.extractfile('hashes.txt'))}
    assert len(rows)==192
    out=dict(changed=sum(r['change'] for r in rows))
    for key in ('directed','world'):
        original={r['key']:r for r in data if r['method']==key}
        for r in rows:
            if key=='directed':
                assert (hashes[key+'/'+r['key']+'.png']!=r['sha256'])==r['change']
        def metrics(r):return np.array([int(r['rank']==1),r['aesthetic'],r['align']])
        delta=np.array([metrics(r)-metrics(original[r['key']]) for r in rows])
        out['minus_'+key]={k:summary(v.reshape(96,2).mean(1),'all') for k,v in zip(['retrieval','aesthetic','align'],delta.T)}
    out['correct']=[sum(x['rank']==1 for x in rows[a:b]) for a,b in [(0,192),(0,64),(64,144),(144,176),(176,192)]]
    out['aesthetic']=float(np.mean([r['aesthetic'] for r in rows]))
    out['two_way']=sum(float(r['margin']>0)+.5*(r['margin']==0) for r in rows[:64])
    print(out)
    Path('room_report.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    if '--render' in sys.argv:render()
    elif '--score' in sys.argv:score()
    else:audit()
