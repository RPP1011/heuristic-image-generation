"""Exploratory framing correction on the development pairs, after seeing Gather."""
from pathlib import Path
import json,sys,hashlib,base64
from build import packed
def render():
    import shutil
    from playwright.sync_api import sync_playwright
    from visible import SCRIPT
    dest=Path('out/focus')
    dest.mkdir(exist_ok=True)
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('gather_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.add_script_tag(content=Path('repair.js').read_text()+Path('focus.js').read_text()+'\nconst closeModel=focusEngine(bank);')
        for p in json.loads(Path('prompts.json').read_text())[:48]:
            for j,seed in enumerate(p['seeds']):
                k=f"{p['index']:02d}-{j}"
                args=[p['text'],seed,'focus']
                result=page.evaluate("""([text,seed,mode])=>{
                    const p=closeModel.run(text,seed,mode);
                    if(!p.cluster.close)throw Error('No framing');
                    return closeModel.draw(p).toDataURL('image/png').split(',')[1];
                }""",args)
                png=base64.b64decode(result)
                (dest/(k+'.png')).write_bytes(png)
                layers=page.evaluate(SCRIPT.replace('engine.','closeModel.'),args)
                rows.append(dict(method='focus',key=k,sha=hashlib.sha256(png).hexdigest(),layers=layers))
        b.close()
    Path('focus_layers.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
def score():
    from score import main
    main(json.loads(Path('focus_layers.json').read_text()),'focus.json')
    report()

def report():
    import numpy as np
    from analyze import summary
    with packed('archive') as a:scores=json.load(a.extractfile('scores.json'))
    scores+=json.loads(Path('focus.json').read_text())
    layers=json.loads(Path('focus_layers.json').read_text())
    print('coverage',np.mean([sum(v for _,_,v in r['layers'])/65536 for r in layers]),
          'below half',sum(any(2*v<t for _,t,v in r['layers']) for r in layers))
    vals={}
    for m in ['grid','gather','focus']:
        s=sorted([r for r in scores if r['method']==m and 'subject' in r],key=lambda r:r['key'])
        assert len(s)==96
        v=np.array([[r['rank']==1,r['align'],r['aesthetic'],r['caption_pair']] for r in s])
        vals[m]=v.reshape(48,2,4).mean(1)
        print(m,v.mean(0).round(5))
    for m in ['grid','gather']:
        print('focus minus',m,np.array([summary(d,'swap') for d in (vals['focus']-vals[m]).T]).round(5))
if __name__=='__main__':{'render':render,'score':score,'report':report}[sys.argv[1]]()
