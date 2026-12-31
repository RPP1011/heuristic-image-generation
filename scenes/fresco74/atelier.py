"""Build and test a portable, network-free stroke and scene inspector."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,zipfile,shutil,base64,cv2 as cv
from plan import read,sha
from paint import png,render
def preview(f,h):
    assert sha(f.read_bytes())==h
    return base64.b64encode(cv.imencode('.jpg',cv.imread(str(f)),[cv.IMWRITE_JPEG_QUALITY,84])[1]).decode()

def main():
    rows=[]
    with zipfile.ZipFile('examples.zip') as z,zipfile.ZipFile('kit.zip') as kit:
        for f in sorted(z.namelist(),reverse=True):
            if not f.endswith('.paint'):continue
            k=f[:-6];g,i=k.split('-')
            p=json.loads(z.read(f))
            q=json.loads(kit.read(k+'.json'))
            key=i+'-0'
            h=read(g+'_hashes')
            assert sha(png(render(p['levels'])))==h['fresco'][key][0]
            p['name']=k
            p['plan']='\n'.join(l['kind']+' · center '+str([l['x'],l['y']])+' · extent '+str(l['extent']) for l in q['layers']) or 'No foreground layers'
            for code,m in [('base','joint'),('ref','reference')]:
                p[code]=preview(Path(g,m,key+'.png'),h[m][key][0])
            rows.append(p)
    doc=Path('atelier.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
    f=Path('studio-viewer.html')
    f.write_text(doc)
    with zipfile.ZipFile('studio.zip','w') as z:z.writestr(zipfile.ZipInfo('studio.html'),doc,compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':1250,'height':880})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f.resolve().as_uri())
        page.select_option('#pick','2')
        page.click('canvas')
        assert 'Pass' in page.inner_text('#info')
        page.screenshot(path='studio.jpg',quality=87)
        page.click('#circle')
        page.click('#mono')
        page.locator('#pass').press('Home')
        assert '1,024 strokes' in page.inner_text('#n')
        page.click('#ref')
        page.wait_for_function("document.querySelector('canvas').getContext('2d').getImageData(512,512,1,1).data[0]!==242")
        page.click('#reset')
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print('STUDIO',len(rows))
if __name__=='__main__':main()
