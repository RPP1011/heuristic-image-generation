"""Offline browser checks. Compare re-rendered PNG bytes to benchmark digests."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil,base64,hashlib,tarfile,json
from build import packed
with packed('archive') as ar:
    hashes={f:v for v,f in (r.decode().split() for r in ar.extractfile('hashes.txt'))}
with packed('extra') as ar:
    import json
    hashes.update({'frame/'+r['key']+'.png':r['sha256'] for r in map(json.loads,ar.extractfile('traces.jsonl'))})
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(Path('interaction_studio.html').resolve().as_uri())
    def wait():
        p.wait_for_function("record && !document.getElementById('png').disabled",timeout=7000)
        assert not p.inner_text('#error')
    wait()
    for i in [0,3,32,35,40,47,63]:
        for mode in ['rules','blind','joint','snap','frame']:
            p.evaluate("([i,m])=>{document.getElementById('mode').value=m;document.getElementById('text').value=db.prompts[i].text;document.getElementById('seed').value=db.prompts[i].seeds[0];return paint()}",[i,mode])
            wait()
            data=p.evaluate("image.toDataURL().split(',')[1]")
            assert hashlib.sha256(base64.b64decode(data)).hexdigest()==hashes[f'{mode}/{i:02d}-0.png'],(mode,i)
    p.evaluate("loadCase(47,0)")
    wait()
    before=p.evaluate('record.plan')
    p.locator('#z0').fill('1.9')
    wait()
    assert p.evaluate('record.plan.objects[1].form.z[0]')==1.9
    assert before['setting']==p.evaluate('record.plan.setting')
    assert before['objects'][1]['ids']==p.evaluate('record.plan.objects[1].ids')
    p.select_option('#view',index=3)
    wait()
    assert p.evaluate('record.plan.objects[1].form.view')==2
    assert p.is_hidden('#study')
    assert p.evaluate("!db.outlines && Object.keys(db.views.catalog).length===79")
    p.evaluate("loadCase(32,0)")
    wait()
    assert p.evaluate('record.plan.objects.length')==2
    data=p.evaluate('image.toDataURL()')
    p.check('#show')
    wait()
    assert p.evaluate('image.toDataURL()')==data
    assert p.evaluate("document.getElementById('result').toDataURL()")!=data
    p.select_option('#motion',index=1)
    wait()
    assert p.evaluate('record.plan.interaction.id')==0
    p.select_option('#mode','joint')
    wait()
    p.wait_for_function("document.querySelectorAll('#inputs canvas').length===4")
    assert p.evaluate('record.plan.objects[1].selection.contributors.length')==3
    p.goto(Path('interaction_study.html').resolve().as_uri())
    wait()
    p.click('#study')
    p.click('#prev')
    assert '64 / 64' in p.inner_text('#info')
    assert p.locator('#gallery figure').count()==6
    p.click('#b')
    p.click('#edit')
    wait()
    p.set_viewport_size({'width':390,'height':850})
    assert p.evaluate('document.body.scrollWidth<=390')
    assert not errors,errors
    print('35 exact PNG matches. Offline controls, fixed background and mobile width passed.')
    b.close()
