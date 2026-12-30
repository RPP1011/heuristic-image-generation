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
            page.goto(Path(f'anchor_{file}.html').resolve().as_uri())
            page.wait_for_function("record && !document.getElementById('png').disabled")
            if file=='studio':
                assert page.evaluate("!!bank.extra && !!bank.parts && !bank.prompts && !bank.strips")
            modes=['gather','site','shadow','light','anchor']
            for i in [0,8,16,24,32,40,48,63,72,95]:
                p=prompts[i]
                for m in modes:
                    img,_,_=generate(page,p['text'],p['seeds'][0],m)
                    assert hashlib.sha256(img).hexdigest()==hashes[f'{m}/{i:02d}-0.png']
                    totals+=1
        page.click('#study')
        page.click('#prev')
        assert '96 / 96' in page.inner_text('#info')
        assert page.locator('#gallery figure').count()==6
        page.click('#b');page.click('#edit')
        assert page.input_value('#text')==prompts[-1]['text']
        generate(page,'A bicycle with a road in the background.',123,'anchor')
        before=page.evaluate('image.toDataURL()')
        page.check('#surfaces')
        assert page.evaluate('record.plan.integration.overlay && image.toDataURL()')!=before
        page.click('#reset')
        assert page.evaluate('image.toDataURL()')==before
        page.check('#showGrid')
        assert page.evaluate('image.toDataURL()')!=before
        page.click('#reset')
        assert page.evaluate('image.toDataURL()')==before
        generate(page,'Four zebras with a road in the background.',123,'anchor')
        page.select_option('#count','6')
        assert page.evaluate('record.plan.cluster.n===6')
        page.click('#reset')
        generate(page,'A bicycle with a road in the background.',123,'anchor')
        old=page.evaluate('record.plan.objects')
        page.select_option('#place',index=2)
        assert old==page.evaluate('record.plan.objects')
        page.check('#solo')
        assert page.evaluate("record.plan.background.solo")
        page.click('#reset')
        assert page.evaluate('image.toDataURL()')==before
        page.evaluate("document.getElementById('backdrop').value='0';paint()")
        assert page.evaluate('record.plan.background.amount')==0
        assert page.evaluate('engine.run("A green bird above a chair and beside a tree",123).layout.rules.length')==2
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        page.click('#study')
        assert page.evaluate('document.body.scrollWidth<=390')
        assert not errors,errors
        b.close()
    print(totals,'exact image checks, edit, reset, gallery and mobile widths passed')
if __name__=='__main__':main()
