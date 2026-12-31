"""Inspect real deformation samples, before shading and scene placement."""
from stream import *
from plan import read
from PIL import Image
import io,base64,shutil
from playwright.sync_api import sync_playwright

def preview(pic,mask):
    f=io.BytesIO()
    x=np.where(mask[:,:,None],rgbbyte(pic),np.array([222,231,235],'uint8'))
    Image.fromarray(x[:,:,::-1]).save(f,format='WEBP',quality=83)
    return base64.b64encode(f.getvalue()).decode()
def main():
    lib=Bank()
    cases=[]
    ids=set()
    logs=read('focus_stream')
    for i,row in enumerate(read('focus')[::2]):
        for j in (0,1):
            p=dict(logs[f'{2*i:02d}-{j}']['layers'][0],ink=1.)
            a,b=p['donors']
            ids.update(p['images'])
            t,d=masks(lib,p)
            target=preview(artwork(lib,a,1.),t)
            options=[]
            for strength in [0,.2,.4,.65,.8,1.]:
                x,m,_=form(lib,dict(p,strength=strength),'stream')
                gap=np.zeros((*m.shape,3),'uint8')
                gap[t&~m]=[43,105,207]
                gap[m&~t]=[140,124,11]
                gap[m&t]=[57,51,36]
                options.append([strength,preview(x,m),preview(gap,t|m),round((t&m).sum()/(t|m).sum()*100,2)])
            cases.append(dict(name=row['term'],case=2*i,second=bool(j),target=target,options=options,ids=[a,b]))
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
        page.wait_for_function("document.images.length===3 && Array.from(document.images).every(im=>im.naturalWidth===192)")
        page.select_option('#pick','95')
        page.locator('#strength').press('Home')
        assert '--case 94 --second --strength 0 ' in page.inner_text('#commands')
        page.locator('#strength').press('End')
        assert '--strength 1 ' in page.inner_text('#commands')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        browser.close()
    print(len(cases),Path('studio.zip').stat().st_size,'STUDIO')
if __name__=='__main__':main()