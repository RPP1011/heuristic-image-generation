"""Exercise the offline UI and verify actor samples against archived PNG hashes."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from sample import generate
import json,shutil,hashlib

def main():
    prompts=json.loads(Path('people/prompts.json').read_text())
    table=json.loads(Path('people/scores.json').read_text())
    expected={(r['method'],r['index'],r['seed']):r['sha256'] for r in table}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('pose_studio.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for i in [0,1,4,9,22,31]:
            p=prompts[i]
            for m in ['clay','random','words','posed']:
                img,record,_=generate(page,p['text'],p['seeds'][1],m)
                assert hashlib.sha256(img).hexdigest()==expected[m,i,1]
        img,record,_=generate(page,'A person holding an umbrella',405,'posed')
        assert record['plan']['objects'][-1]['kind']=='actor'
        assert len(record['plan']['objects'][-1]['joints'])==13
        before=page.evaluate('image.toDataURL()')
        page.evaluate("document.getElementById('sun').value='90';paint()")
        assert before!=page.evaluate('image.toDataURL()')
        page.click('#reset')
        assert before==page.evaluate('image.toDataURL()')
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        assert not errors,errors
        browser.close()
    print('Verified 24 renders, lighting, reset and mobile width')
if __name__=='__main__':main()
