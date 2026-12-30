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
    p.goto(Path('furniture_studio.html').resolve().as_uri())
    def wait():
        p.wait_for_function("record && !document.getElementById('png').disabled",timeout=7000)
        assert not p.inner_text('#error')
    wait()
    for i in [0,1,16,20,32,43,48,49,64,67,80,95]:
        for mode in ['contact','solid','pooled','fitted','distinct']:
            p.evaluate("([i,m])=>{document.getElementById('mode').value=m;document.getElementById('text').value=db.prompts[i].text;document.getElementById('seed').value=db.prompts[i].seeds[0];return paint()}",[i,mode])
            wait()
            data=p.evaluate("image.toDataURL().split(',')[1]")
            assert hashlib.sha256(base64.b64decode(data)).hexdigest()==hashes[f'{mode}/{i:02d}-0.png'],(mode,i)
    p.evaluate("""()=>{document.getElementById('text').value='A wooden bench in a park.';document.getElementById('mode').value='fitted';return paint()}""")
    wait()
    before=p.evaluate('record.plan.objects[0].box')
    for slot in ['0','5']:
        p.select_option('#prototype',slot)
        wait()
        assert p.evaluate('record.plan.objects[0].construction.slot')==int(slot)
        assert p.evaluate('record.plan.objects[0].box')==before
    p.check('#isolate')
    wait()
    assert p.evaluate("record.plan.objects.length")==0
    p.uncheck('#isolate')
    wait()
    p.check('#show')
    wait()
    assert p.evaluate("document.getElementById('result').toDataURL()!==image.toDataURL()")
    p.goto(Path('furniture_study.html').resolve().as_uri())
    wait()
    p.click('#study')
    p.click('#prev')
    assert '96 / 96' in p.inner_text('#info')
    assert p.locator('#gallery figure').count()==6
    p.click('#b')
    p.click('#edit')
    wait()
    p.set_viewport_size({'width':390,'height':850})
    assert p.evaluate('document.body.scrollWidth<=390')
    assert not errors,errors
    print('60 exact PNG matches. Offline controls, fixed background and mobile width passed.')
    b.close()
