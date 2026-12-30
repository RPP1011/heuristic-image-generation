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
    p.goto(Path('support_studio.html').resolve().as_uri())
    def wait():
        p.wait_for_function("record && !document.getElementById('png').disabled",timeout=7000)
        assert not p.inner_text('#error')
    wait()
    for i in [0,1,2,20,34,43,64,65,66,67,91,95]:
        for mode in ['camera','boxes','snap','contact']:
            p.evaluate("([i,m])=>{document.getElementById('mode').value=m;document.getElementById('text').value=db.prompts[i].text;document.getElementById('seed').value=db.prompts[i].seeds[0];return paint()}",[i,mode])
            wait()
            data=p.evaluate("image.toDataURL().split(',')[1]")
            assert hashlib.sha256(base64.b64decode(data)).hexdigest()==hashes[f'{mode}/{i:02d}-0.png'],(mode,i)
    p.evaluate("loadCase(0,0)")
    wait()
    assert p.evaluate("record.plan.support.active")
    before=p.evaluate("record.plan.objects[0].box")
    p.locator('#shift').fill('0.41')
    wait()
    assert p.evaluate("record.plan.objects[0].box")!=before
    p.check('#isolate')
    wait()
    assert p.evaluate("record.plan.objects.length")==0
    p.uncheck('#isolate')
    wait()
    p.evaluate("loadCase(64,0)")
    wait()
    assert p.evaluate("record.plan.objects.some(o=>o.name==='blanket')")
    assert p.evaluate("Object.keys(record.sources).some(s=>s.startsWith('fabric'))")
    p.check('#show')
    wait()
    assert p.evaluate("document.getElementById('result').toDataURL()!==image.toDataURL()")
    p.goto(Path('support_study.html').resolve().as_uri())
    wait()
    p.click('#study')
    p.click('#prev')
    assert '96 / 96' in p.inner_text('#info')
    assert p.locator('#gallery figure').count()==5
    p.click('#b')
    p.click('#edit')
    wait()
    p.set_viewport_size({'width':390,'height':850})
    assert p.evaluate('document.body.scrollWidth<=390')
    assert not errors,errors
    print('48 exact PNG matches. Offline controls, fixed background and mobile width passed.')
    b.close()
