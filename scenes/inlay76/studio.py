"""Build the standalone editor and test its JSON export without network access."""
from pieces import *
import base64,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image,ImageDraw,ImageFont
def studio():
    groups=families()
    data=dict(subjects=programs(),groups=groups,banks={k:base64.b64encode(shapes().read(k+'.bin')).decode()
        for k in sorted(set(groups.values()))},license=shapes().read('NOTICES.txt').decode())
    doc=Path('edit.html').read_text().replace('PAYLOAD',json.dumps(data,separators=(',',':')).replace('<',r'\u003c'))
    Path('studio.html').write_text(doc)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True,viewport={'width':390,'height':850})
        errs=[]
        p.on('pageerror',lambda e:errs.append(str(e)))
        p.goto(Path('studio.html').resolve().as_uri())
        assert p.locator('#subject option').count()==852
        assert p.evaluate('document.body.scrollWidth<=390'),errs
        p.select_option('#subject','guitar')
        p.select_option('#style','noto')
        p.click('#picture')
        p.select_option('#part','0')
        p.click('#hide');p.click('#blocks')
        with p.expect_download() as d:p.click('#save')
        v=json.loads(d.value.path().read_text())
        assert not v['pieces'][0][2] and v['rectangles']
        assert v['name']=='guitar' and v['first']=='noto' and decode(v).sum()
        p.click('#blocks');p.click('#reset')
        p.locator('#mask').evaluate("e=>{e.value=47;e.dispatchEvent(new Event('input'))}")
        with p.expect_download() as d:p.click('#save')
        v=json.loads(d.value.path().read_text())
        assert v['pieces'][0][7]%128==47 and not v['rectangles'] and decode(v).sum()
        p.set_viewport_size({'width':990,'height':820})
        p.select_option('#subject','whale')
        p.select_option('#style','fluent')
        p.screenshot(path='studio.jpg',full_page=True,quality=90)
        assert not errs,errs
        b.close()
    with zipfile.ZipFile('kit.zip','w') as z:
        for f in ['studio.html','draw.py','pieces.py','inlay.zip','NOTICES.txt']:
            z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    print('STUDIO',Path('kit.zip').stat().st_size)
def examples():
    labels=['whale','guitar','honeybee','camera','frog','owl','cat','bullet train']
    rows=json.loads(Path('isolated_rows.json').read_text())
    names=[q['label'] for q in rows]
    corpus=np.load('plates.npy',mmap_mode='r')
    im=Image.new('RGB',(980,1410),'#f4f2ec')
    d=ImageDraw.Draw(im)
    def title(x,y,t,n=17):
        d.text((x,y),t,fill='#183937',font=ImageFont.truetype('DejaVuSans-Bold.ttf',n))
    for j,t in enumerate(['Fluent','Catalog','Blocks','Inlay','Cross']):title(157+j*165,20,t)
    for i,name in enumerate(labels):
        k=names.index(name);r=rows[k]
        y=55+i*164
        title(13,y+46,name);title(13,y+75,str(r['n'])+' parts',14);title(13,y+97,r['first'],14)
        for j in range(5):im.paste(Image.fromarray(corpus[5*k+j]),(154+165*j,y))
    title(15,1374,'Adapted from Microsoft Fluent (MIT), Twemoji contributors (CC BY 4.0) and Google Noto (Apache 2.0). See NOTICES.txt.',13)
    im.save('parts.jpg',quality=94)
if __name__=='__main__':studio();examples()
