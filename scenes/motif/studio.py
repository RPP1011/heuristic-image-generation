"""Package a self-contained vector editor. Geometry and photo credits come from the fit."""
from press import *
from plan import read,save
def build():
    db=model()
    plates=get_db()
    for name,parts in plates.items():
        for j,templates in enumerate(parts):
            t=db['classes'][name][j]
            f=delta(t,'surface',[0,0,0],(-1,),1.)
            a,b=np.mean(f[96*96:].reshape(-1,2),axis=0)
            base=cv.cvtColor(rgbbyte(np.array([[[152,128+a*2.2,128+b*2.2]]])),cv.COLOR_Lab2BGR)[0,0]
            for v in templates:
                v['tone']='#'+bytes(base[::-1]).hex()
                v['aspect']=t['aspect'][1:]
    payload=dict(plates=plates,credits={r['image']:r for r in read('sources')})
    html=Path('studio.html').read_text().replace('/*FIT*/null',json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'))
    Path('press-studio.html').write_text(html)
    with zipfile.ZipFile('studio.zip','w') as z:z.writestr('press-studio.html',html.encode(),compress_type=zipfile.ZIP_DEFLATED)
def test():
    from playwright.sync_api import sync_playwright
    import shutil,xml.etree.ElementTree as ET
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':844})
        page.goto(Path('press-studio.html').resolve().as_uri())
        assert page.locator('#kind option').count()==80
        assert page.evaluate('document.body.scrollWidth<=390')
        before=page.inner_html('#art')
        page.select_option('#kind','cat')
        page.click('#add')
        page.select_option('#kind','dog')
        page.click('#mirror')
        assert page.locator('#art g').count()==2
        page.locator('#x').focus()
        page.keyboard.press('Home')
        assert page.inner_html('#art')!=before
        page.click('#reset')
        assert page.inner_html('#art')==before
        with page.expect_download() as d:page.click('#download')
        root=ET.parse(d.value.path()).getroot()
        assert root.attrib['width']=='1024' and 'creativecommons' in ET.tostring(root).decode()
        page.set_viewport_size({'width':1360,'height':920})
        page.screenshot(path='editor.jpg',quality=86)
        b.close()
    print('VERIFIED')
if __name__=='__main__':build();test()
