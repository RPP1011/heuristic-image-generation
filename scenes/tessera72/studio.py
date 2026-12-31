"""Build the offline controls and check every selectable object in headless Chromium."""
from draw import Portable,record
from tessera import unpack
from pathlib import Path
import json,numpy as np,base64,cv2 as cv,shutil
from playwright.sync_api import sync_playwright
def enc(a):return base64.b64encode(a).decode()
def build():
    items=[]
    for f in sorted(Path('examples').glob('*.json'),key=lambda f:(f.stem!='natural-08',f.name)):
        p=json.loads(f.read_text())
        image=cv.resize(cv.imread(str(f.with_suffix('.png'))),(240,240),interpolation=cv.INTER_AREA)
        scene=enc(cv.imencode('.webp',image)[1])
        credits='\n\n'.join(f"{r['title']} by {r['author']}\n{r['url']}\n{r['license']}" for r in p['credits'])
        for i,q in enumerate(p['layers']):
            if len(q.get('tree',{}).get('shape',[]))!=5:continue
            v,parts=unpack(record(Portable(p),q))
            t=q['tree']
            assert v['ids']==t['ids']
            items.append(dict(name=q['kind'],file=f.name,layer=i,values=t['shape'],boxes=t['boxes'],
                planes=[enc(np.rint(a*64).astype('<i2').tobytes()) for a in parts],
                credits=credits,scene=scene,prompt=p['text']))
    dest=Path('studio.html')
    dest.write_text(Path('panel.html').read_text().replace('PAYLOAD',json.dumps(items,separators=(',',':')).replace('<','\\u003c')))
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'),args=['--no-sandbox'])
        page=b.new_page(offline=True,viewport={'width':390,'height':844})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_default_timeout(5000)
        page.goto(dest.resolve().as_uri())
        for j,item in enumerate(items):
            page.select_option('#pick',str(j))
            assert item['file'] in page.inner_text('#cmd')
            page.wait_for_function('document.images[0].naturalWidth>0')
            assert page.evaluate('document.documentElement.scrollWidth<=390')
        page.click('#reset')
        first=page.evaluate('document.querySelector("canvas").toDataURL()')
        page.click('#zero')
        assert page.evaluate('document.querySelector("canvas").toDataURL()')!=first
        page.click('#sample')
        page.click('[data-id=color]')
        page.locator('#sliders input').nth(2).press('End')
        assert '--channel color' in page.inner_text('#cmd') and '--axis 2 2.5' in page.inner_text('#cmd')
        page.click('#mask');page.click('#boxes')
        page.set_viewport_size({'width':1090,'height':880})
        page.reload()
        page.mouse.move(2,2)
        page.screenshot(path='studio.png',full_page=True)
        assert not errors,errors
        b.close()
    print(len(items),'objects tested')
if __name__=='__main__':build()
