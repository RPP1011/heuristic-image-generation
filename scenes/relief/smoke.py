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
    p.goto(Path('relief_studio.html').resolve().as_uri())
    def wait():
        p.wait_for_function("record && !document.getElementById('png').disabled",timeout=7000)
        assert not p.inner_text('#error')
    wait()
    for i in [0,1,16,20,32,43,48,49,64,67,80,95]:
        for mode in ['directed','tone','grain','relief','joint']:
            p.evaluate("([i,m])=>{document.getElementById('mode').value=m;document.getElementById('text').value=db.prompts[i].text;document.getElementById('seed').value=db.prompts[i].seeds[0];return paint()}",[i,mode])
            wait()
            data=p.evaluate("image.toDataURL().split(',')[1]")
            assert hashlib.sha256(base64.b64decode(data)).hexdigest()==hashes[f'{mode}/{i:02d}-0.png'],(mode,i)
    p.evaluate("""()=>{document.getElementById('text').value='A zebra on the grass.';document.getElementById('mode').value='directed';return paint()}""")
    wait()
    before=p.evaluate('record.plan.objects[0].box')
    original=p.evaluate('image.toDataURL()')
    pt=p.evaluate("""()=>{
      const ids=runner.preview(record.plan).ids;
      // Pick an interior pixel so fractional CSS coordinates cannot land off-mask.
      let i=0,depth=-1;
      for(let k=0;k<ids.length;k++)if(ids[k]){
        let d=0;
        for(const u of [-145,-144,-143,-1,1,143,144,145])d+=ids[k+u]===ids[k];
        if(d>depth){depth=d;i=k}
      }
      if(depth!==8)throw Error('Missing interior');
      const box=document.querySelector('#segment canvas').getBoundingClientRect();
      return {x:(i%144+.5)*box.width/144,y:(Math.floor(i/144)+.5)*box.height/144};
    }""")
    p.locator('#segment canvas').click(position=pt)
    wait()
    assert p.evaluate('record.plan.paintProgram.zone>0')
    p.select_option('#donor','1')
    wait()
    assert p.evaluate('record.plan.objects[0].ids.length')==2
    assert p.evaluate('image.toDataURL()')!=original
    assert p.evaluate('record.plan.objects[0].box')==before
    p.click('#clearRegion')
    wait()
    assert p.evaluate('image.toDataURL()')==original
    p.check('#isolate')
    wait()
    assert p.evaluate("record.plan.objects.length")==0
    p.uncheck('#isolate')
    wait()
    p.check('#show')
    wait()
    assert p.evaluate("document.getElementById('result').toDataURL()!==image.toDataURL()")
    p.goto(Path('relief_study.html').resolve().as_uri())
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
