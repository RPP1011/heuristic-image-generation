"""Create an offline, four-part visual editor for the controlled nouns."""
from parts import *
from plan import read
from PIL import Image
import io,base64,shutil
from playwright.sync_api import sync_playwright
def url(x):
    f=io.BytesIO()
    if x.ndim==2:
        Image.fromarray((x+1).astype('uint8')).save(f,format='PNG')
        kind='png'
    else:
        Image.fromarray(rgbbyte(x)[:,:,::-1]).save(f,format='WEBP',quality=80)
        kind='webp'
    return 'data:image/'+kind+';base64,'+base64.b64encode(f.getvalue()).decode()
def main():
    lib=Bank()
    cases=[]
    ids=set()
    for i,row in enumerate(read('focus')[::2]):
        for j in (0,1):
            p=read('focus_intact')[f'{2*i:02d}-{j}']['layers'][0]
            a,b=p['donors']
            ids.update(p['images'])
            target,g,h,_=compose(lib,dict(p,ink=1.),'intact',True)
            source=artwork(lib,b)
            if p['reflect']:source=source[:,::-1]
            pictures=[url(g),url(h),url(target),url(source)]
            for k in range(4):
                x=compose(lib,dict(p,ink=1.,take=[k]*4),'custom',True)[0]
                pictures.append(url(x))
            cases.append(dict(name=row['term'],pictures=pictures,layer=p,case=2*i,second=bool(j)))
    credits=[r for r in read('extra_sources') if r['image'] in ids]
    assert {r['image'] for r in credits}==ids
    doc=Path('studio.html').read_text().replace('PAYLOAD',json.dumps(dict(cases=cases,credits=credits),separators=(',',':')).replace('<',r'\u003c'))
    Path('studio-viewer.html').write_text(doc)
    with zipfile.ZipFile('studio.zip','w') as z:z.writestr(zipfile.ZipInfo('studio.html',date_time=(2020,1,1,0,0,0)),doc.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True,viewport={'width':390,'height':860})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('studio-viewer.html').resolve().as_uri())
        page.wait_for_function("document.body.dataset.ready==='0'")
        page.click('#reset')
        orig=page.locator('#mix').screenshot()
        page.click('#learned')
        assert orig!=page.locator('#mix').screenshot()
        page.select_option('#pick','95')
        page.wait_for_function("document.body.dataset.ready==='95'")
        page.select_option('#slot2','1')
        assert page.input_value('#slot2')=='1'
        page.locator('details summary').first.click()
        assert '--part 2 --from-part 1' in page.inner_text('#commands')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        browser.close()
    print(len(cases),Path('studio.zip').stat().st_size,'STUDIO')
if __name__=='__main__':main()