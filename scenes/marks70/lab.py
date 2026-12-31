"""Build the offline microscope from the same six portable programs as the examples."""
from marks import *
from pathlib import Path
from plan import read
from playwright.sync_api import sync_playwright
import shutil,json

def build():
    rows=[]
    with zipfile.ZipFile('patterns.zip') as z:
        for f in sorted(Path('examples').glob('*-??.json'),key=lambda f:(f.stem.startswith('fresh'),f.name)):
            p=json.loads(f.read_text())
            for j,q in enumerate(p['layers']):
                s=q.get('marks')
                if not s:continue
                key=q['donors'][1]
                mask=paths(p['assets'][str(key)]['outline'])
                source=next(v for v in p['credits'] if v['image']==q['images'][1])
                credit=' · '.join(str(source[k]) for k in ('title','author','url','license'))
                raw=z.read(str(key)+'.bin')
                assert s['levels'][0]['codes']==b64(raw[432:720])
                rows.append(dict(file=f.name,j=j,name=q['kind']+' / '+str(key),text=p['text'],credit=credit,
                    mask=b64(np.packbits(mask).tobytes()),wash=s['wash'],coarse=s['levels'][0]['codes'],
                    fine=s['levels'][1]['codes'],fitted=b64(raw[720:])))
        data=dict(rows=rows,book=b64(z.read('book.bin')),kids=b64(z.read('child.bin')),usage=read('fit_stats')['usage'])
    doc=Path('lab.html').read_text().replace('PAYLOAD',json.dumps(data,separators=(',',':')).replace('<',r'\u003c'))
    f=Path('studio.html');f.write_text(doc)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':860})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f.resolve().as_uri())
        def snapshot():return page.evaluate("document.querySelector('#object').toDataURL()")
        initial=snapshot()
        page.click('#again')
        assert snapshot()!=initial
        page.click('#reset')
        assert snapshot()==initial
        page.click('#fitted')
        assert snapshot()!=initial
        page.click('#grid');page.click('#small')
        page.locator('#object').press('ArrowLeft')
        page.locator('#glyphs').press('ArrowRight')
        page.locator('#amp').press('End')
        assert '1 11 12' in page.inner_text('#cmd') and '255' in page.inner_text('#cmd')
        for i in range(len(rows)):
            page.select_option('#pick',str(i))
            assert rows[i]['file'] in page.inner_text('#cmd')
            assert page.evaluate('document.body.scrollWidth<=390')
        assert not errors,errors
        b.close()
    print('STUDIO',len(rows),f.stat().st_size)
if __name__=='__main__':build()
