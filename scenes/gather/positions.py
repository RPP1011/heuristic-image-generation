"""Counterfactual grid centers with all other drawing parameters fixed."""
from pathlib import Path
from build import packed
import json,sys,base64,hashlib

JS="""([text,seed])=>{
 const p=engine.run(text,seed,'gather'),g=engine.run(text,seed,'grid');
 for(const o of p.objects)o.xy=g.objects.find(b=>b.member===o.member).xy;
 return [p,engine.draw(p).toDataURL('image/png').split(',')[1]];
}"""
def render():
    import shutil
    from playwright.sync_api import sync_playwright
    out=Path('out/recentered')
    out.mkdir(parents=True,exist_ok=True)
    with packed('archive') as a:
        plans={(r['method'],r['key']):r['program'] for r in map(json.loads,a.extractfile('traces.jsonl'))}
    files={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('gather_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for p in json.loads(Path('prompts.json').read_text())[:48]:
            for j,seed in enumerate(p['seeds']):
                key=f"{p['index']:02d}-{j}"
                plan,encoded=page.evaluate(JS,[p['text'],seed])
                expected=plans['gather',key]
                xy={o['member']:o['xy'] for o in plans['grid',key]['objects']}
                for o in expected['objects']:o['xy']=xy[o['member']]
                assert expected==plan
                png=base64.b64decode(encoded)
                files[key]=hashlib.sha256(png).hexdigest()
                (out/(key+'.png')).write_bytes(png)
        b.close()
    Path('position_hashes.json').write_text(json.dumps(files,indent=1)+'\n')

def score():
    from score import main
    main([dict(method='recentered',key=k) for k in json.loads(Path('position_hashes.json').read_text())],'positions.json')
    report()

def report():
    from analyze import summary
    import numpy as np
    with packed('archive') as a:
        scores=json.load(a.extractfile('scores.json'))
    scores+=json.loads(Path('positions.json').read_text())
    fields=['align','aesthetic','correct','subject','caption_pair']
    values={}
    for m in ['grid','recentered','gather']:
        t=sorted([r for r in scores if r['method']==m and 'subject' in r],key=lambda r:r['key'])
        assert len(t)==96
        for r in t:r['correct']=r['rank']==1
        values[m]=np.array([[r[f] for f in fields] for r in t]).reshape(48,2,len(fields)).mean(1)
        print(m,dict(zip(fields,values[m].mean(0).round(5).tolist())))
    print('gather minus recentered')
    for f,d in zip(fields,(values['gather']-values['recentered']).T):
        print(f,np.round(summary(d,'swap'),5))
if __name__=='__main__':{'render':render,'score':score,'report':report}[sys.argv[1]]()
