"""Use identical content and intervene on the shared light only."""
from pathlib import Path
import json,shutil,hashlib
from playwright.sync_api import sync_playwright
from sample import generate
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page=b.new_page(offline=True)
    page.goto(Path('world_studio.html').resolve().as_uri())
    page.wait_for_function("record && !document.getElementById('png').disabled")
    assert page.evaluate("!Object.hasOwn(db,'scores') && !Object.hasOwn(db,'targets')")
    page.evaluate('db.prompts=[]')
    prompts=json.loads(Path('prompts.json').read_text())
    checks=[]
    for i in range(0,32,2):
        p=prompts[i]
        text=p['text'].rsplit(' in bright daylight',1)[0].rsplit(' under an overcast sky',1)[0]+'.'
        for seed in p['seeds']:
            original=None
            row=dict(i=i,seed=seed,text=text)
            for sky in (['day','night'] if i%4==0 else ['cloud','dusk']):
                page.evaluate("s=>document.getElementById('weather').value=s",sky)
                x,q,_=generate(page,text,seed,'world')
                plan=q['plan'];env=plan.pop('world')
                assert env['time']==sky
                if original is not None:
                    assert plan==original and env['raster']==row['raster']
                    assert hashlib.sha256(x).hexdigest()!=first
                else:
                    original=plan;first=hashlib.sha256(x).hexdigest()
                row['raster']=env['raster']
                row[sky]=hashlib.sha256(x).hexdigest()
            checks.append(row)
    Path('checks.json').write_text(json.dumps(checks,indent=1)+'\n')
    print(len(checks),'light changes with the same content and foreground raster')
    b.close()
