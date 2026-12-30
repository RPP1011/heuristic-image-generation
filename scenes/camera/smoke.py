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
    p.goto(Path('camera_studio.html').resolve().as_uri())
    def wait():
        p.wait_for_function("record && !document.getElementById('png').disabled",timeout=7000)
        assert not p.inner_text('#error')
    wait()
    for i in [0,3,13,20,34,43,61,70,91,95]:
        for mode in ['fixed','category','scale','camera']:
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
    assert p.evaluate("!db.pairs && Object.keys(db.structures).length===23")
    p.evaluate("loadCase(0,0)")
    wait()
    assert p.evaluate('record.plan.objects.map(o=>o.name)')[0]=='bicycle'
    data=p.evaluate('image.toDataURL()')
    p.check('#show')
    wait()
    assert p.evaluate('image.toDataURL()')==data
    assert p.evaluate("document.getElementById('result').toDataURL()")!=data
    assert p.evaluate("!db.val && !db.photo")
    p.select_option('#part','wheel')
    wait()
    p.select_option('#tint','red')
    wait()
    assert p.evaluate("record.plan.objects[0].parts.choices.find(x=>x.name==='wheel').color")=='red'
    assert p.evaluate('image.toDataURL()')!=data
    assert p.evaluate('record.plan.setting')==before['setting']
    p.select_option('#slot',index=4)
    wait()
    assert p.evaluate("record.plan.objects[0].parts.choices.find(x=>x.name==='wheel').slot")==3
    p.wait_for_function("document.querySelectorAll('#inputs canvas').length===2")
    before=p.evaluate('record.plan')
    p.locator('#zoom').fill('0.6')
    wait()
    assert p.evaluate('record.plan.objects[0].box[2]')<before['objects'][0]['box'][2]
    p.check('#isolate')
    wait()
    assert p.evaluate('record.plan.objects.length')==0
    p.uncheck('#isolate')
    wait()
    p.locator('#zoom').fill('1')
    wait()
    assert p.evaluate('record.plan.objects')==before['objects']
    p.evaluate("loadCase(18,0)")
    wait()
    p.select_option('#mode','directed')
    wait()
    assert p.evaluate("record.plan.camera.instructions.x") == .25
    assert p.evaluate("record.plan.camera.delivered[1]") < .4
    p.goto(Path('camera_study.html').resolve().as_uri())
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
    print('40 exact PNG matches. Offline controls, fixed background and mobile width passed.')
    b.close()
