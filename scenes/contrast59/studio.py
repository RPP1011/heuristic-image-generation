"""Inspect exactly the registered surfaces measured in surface.py."""
from contrast import *
import io,zipfile,base64,shutil
from PIL import Image
from playwright.sync_api import sync_playwright
def preview(x,m):
    a=np.clip(m,0,1)[:,:,None]
    im=Image.fromarray(rgbbyte(x*a+239*(1-a)))
    b=io.BytesIO()
    im.save(b,format='WEBP',quality=85)
    return base64.b64encode(b.getvalue()).decode()
def main():
    E=Engine('whole')
    plans=read('focus_whole')
    bank={c['image']:c for c in read('extra_sources')}
    rows=[]
    for k,v in sorted(read('surface').items()):
        p=plans[k]['layers'][0]
        x,m,r=synth(E.atlas,dict(p),'straight')
        y,n=bands(E.atlas,dict(p))
        rows.append(dict(**v,key=k,seed=plans[k]['seed'],layer=p,
            credits=[bank[i] for i in v['images']],
            pics=[preview(r['a'],r['ma']>0),preview(r['b'],r['mb']>0),preview(x,m),preview(y,n)]))
    doc=Path('studio.html').read_text().replace('PAYLOAD',json.dumps(rows).replace('<',r'\u003c'))
    Path('studio-viewer.html').write_text(doc)
    with zipfile.ZipFile('studio.zip','w') as z:z.writestr(zipfile.ZipInfo('studio.html',date_time=(2020,1,1,0,0,0)),doc.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':860})
        page.goto(Path('studio-viewer.html').resolve().as_uri())
        page.click('#next')
        assert page.input_value('#pick')=='1'
        page.select_option('#pick','94')
        page.locator('#slide').press('Home')
        assert page.locator('#blend').evaluate('x=>x.style.opacity')=='0'
        page.wait_for_function('document.images.length===6 && Array.from(document.images).every(im=>im.naturalWidth===192)')
        assert page.evaluate('document.body.scrollWidth<=390')
        b.close()
    print(len(rows),Path('studio.zip').stat().st_size,'STUDIO')
if __name__=='__main__':main()