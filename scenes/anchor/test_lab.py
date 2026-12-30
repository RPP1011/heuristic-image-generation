"""Verify that the offline interactive lab reproduces both studies."""
from pathlib import Path
import hashlib,json,shutil
from playwright.sync_api import sync_playwright
from build import packed
from sample import generate

def main():
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    prompts=json.loads(Path('prompts.json').read_text())
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('anchor_lab.html').resolve().as_uri())
        page.wait_for_function("record && relief.size===160 && !document.getElementById('png').disabled")
        assert page.input_value('#detailMode')=='aligned'
        for m in ['base','aligned','shift']:
            page.select_option('#detailMode',m)
            if m!='base':lookup=json.loads(Path(m+'.json').read_text())
            for i in [4,40,48,53,63,95]:
                p=prompts[i]
                png,rec,_=generate(page,p['text'],p['seeds'][0],'anchor')
                k=f'{i:02d}-0'
                exp=hashes[f'anchor/{k}.png'] if m=='base' else lookup[k]
                assert hashlib.sha256(png).hexdigest()==exp,(m,k)
                assert rec['plan']['detail']['mode']==m and rec['credit']
        page.evaluate("document.getElementById('detailAmount').value='0';paint()")
        png,_,_=generate(page,p['text'],p['seeds'][0],'anchor')
        assert hashlib.sha256(png).hexdigest()==hashes[f'anchor/{k}.png']
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        page.click('#study')
        assert page.locator('#gallery figure').count()==6
        page.select_option('#cases','48')
        page.click('#edit')
        assert page.input_value('#detailMode')=='base'
        assert page.input_value('#text')==prompts[48]['text']
        assert page.input_value('#detailAmount')=='1'
        assert not errors,errors
        browser.close()
    print('Lab passed 19 PNG checks, offline editing and mobile width')
if __name__=='__main__':main()
