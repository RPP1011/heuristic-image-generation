"""Ensure offline rendering, model separation, curve edits and gallery navigation work."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil,hashlib,json
from build import packed
from sample import generate


def main():
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    prompts=json.loads(Path('prompts.json').read_text())
    totals=0
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        for file in ['studio','study']:
            page.goto(Path(f'clay_{file}.html').resolve().as_uri())
            page.wait_for_function("record && !document.getElementById('png').disabled")
            if file=='studio':
                assert page.evaluate("!!bank.extra && !!bank.parts && !bank.prompts && !bank.strips")
            modes=['contact','hollow','structure','light','clay']
            for i in [0,1,4,11,48,60,76,102,117,143]:
                p=prompts[i]
                for m in modes:
                    img,_,_=generate(page,p['text'],p['seeds'][0],m)
                    assert hashlib.sha256(img).hexdigest()==hashes[f'{m}/{i:02d}-0.png']
                    totals+=1
        page.click('#study')
        page.click('#prev')
        assert '144 / 144' in page.inner_text('#info')
        assert page.locator('#gallery figure').count()==6
        page.click('#b');page.click('#edit')
        assert page.input_value('#text')==prompts[-1]['text']
        p=prompts[49]
        generate(page,p['text'],p['seeds'][0],'clay')
        before=page.evaluate('image.toDataURL()')
        k=page.evaluate('record.plan.objects[0].ops[0].arcs[0].bend')
        page.select_option('#bend',str((k+1)%96))
        assert page.evaluate('record.plan.objects[0].ops[0].arcs[0].bend')==(k+1)%96
        assert page.evaluate('image.toDataURL()')!=before
        page.click('#reset')
        assert page.evaluate('image.toDataURL()')==before
        page.evaluate("document.getElementById('sun').value='70';paint()")
        assert page.evaluate('image.toDataURL()')!=before
        page.click('#reset')
        assert page.evaluate('image.toDataURL()')==before
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        page.click('#study')
        assert page.evaluate('document.body.scrollWidth<=390')
        assert not errors,errors
        b.close()
    print(totals,'exact image checks, edit, reset, gallery and mobile widths passed')
if __name__=='__main__':main()
