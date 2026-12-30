"""Offline browser checks. Compare re-rendered PNG bytes to benchmark digests."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil,base64,hashlib,tarfile,json
from build import packed
with packed('archive') as ar:
    hashes={f:v for v,f in (r.decode().split() for r in ar.extractfile('hashes.txt'))}
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(Path('grammar_studio.html').resolve().as_uri())
    def wait():
        p.wait_for_function("record && !document.getElementById('png').disabled",timeout=7000)
        assert not p.inner_text('#error')
    wait()
    for i in [0,3,13,20,34,43,61]:
        for mode in ['grammar','nearest','fixed','local']:
            p.evaluate("([i,m])=>{document.getElementById('mode').value=m;document.getElementById('text').value=db.prompts[i].text;document.getElementById('seed').value=db.prompts[i].seeds[0];return paint()}",[i,mode])
            wait()
            data=p.evaluate("image.toDataURL().split(',')[1]")
            assert hashlib.sha256(base64.b64decode(data)).hexdigest()==hashes[f'{mode}/{i:02d}-0.png'],(mode,i)
    p.evaluate("loadCase(0,0)")
    wait()
    before=p.evaluate('record.plan')
    p.locator('#z0').fill('1.9')
    wait()
    assert p.evaluate('record.plan.objects[0].form.z[0]')==1.9
    assert before['setting']==p.evaluate('record.plan.setting')
    assert before['objects'][0]['ids']==p.evaluate('record.plan.objects[0].ids')
    p.select_option('#view',index=3)
    wait()
    assert p.evaluate('record.plan.objects[0].form.view')==2
    assert p.is_hidden('#study')
    assert p.evaluate("!db.views && Object.keys(db.shapes).length===79")
    p.evaluate("loadCase(0,0)")
    wait()
    assert p.evaluate('record.plan.objects.map(o=>o.name)')==['cat','backpack']
    data=p.evaluate('image.toDataURL()')
    p.check('#show')
    wait()
    assert p.evaluate('image.toDataURL()')==data
    assert p.evaluate("document.getElementById('result').toDataURL()")!=data
    assert p.evaluate("!db.val && !db.photo")
    p.select_option('#limit',value='16')
    wait()
    assert p.evaluate('record.plan.objects[0].glyph.patches')==0
    p.select_option('#limit',value='128')
    wait()
    p.select_option('#mode','grammar')
    wait()
    assert p.evaluate('record.plan.objects[0].glyph.distinct')>0
    wait()
    p.wait_for_function("document.querySelectorAll('#inputs canvas').length===4")
    assert p.evaluate('record.plan.objects[0].glyph.placement.tiles.length')==16
    assert p.locator('#viewinfo span').count()==16
    p.goto(Path('grammar_study.html').resolve().as_uri())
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
    print('28 exact PNG matches. Offline controls, fixed background and mobile width passed.')
    b.close()
