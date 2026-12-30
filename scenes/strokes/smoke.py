"""Ensure offline rendering, model separation, curve edits and gallery navigation work."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil,hashlib,json
from build import packed
from sample import generate
from prompts import HELD,SEEN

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
        for file in ['studio','extended','study']:
            page.goto(Path(f'stroke_{file}.html').resolve().as_uri())
            page.wait_for_function("record && !document.getElementById('png').disabled")
            if file=='studio':
                assert page.evaluate("!bank.extra && !bank.prompts && !bank.strips")
                assert not set(page.evaluate('Object.keys(bank.programs)')).intersection(HELD)
                assert not set(page.evaluate('bank.alphabetClasses')).intersection(HELD+SEEN)
            modes=['transfer','direct','chords']+(['support'] if file!='studio' else [])
            for i in [0,1,24,27,33,48,60,76,85,95]:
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
        p=prompts[49]
        generate(page,p['text'],p['seeds'][0],'transfer')
        before=page.evaluate('image.toDataURL()')
        k=page.evaluate('record.plan.objects[0].ops[0].arcs[0].bend')
        page.select_option('#bend',str((k+1)%96))
        assert page.evaluate('record.plan.objects[0].ops[0].arcs[0].bend')==(k+1)%96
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
