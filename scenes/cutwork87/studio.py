"""Generate a local layer editor and test a browser export against the full program."""
from draw import render,edit,encode,sha
from paint import tone
from plan import read
import cv2 as cv,numpy as np,json,zipfile,shutil,base64
from pathlib import Path
from playwright.sync_api import sync_playwright
def reduced(x,maxside):
    w,h=x.shape[1],x.shape[0];r=min(1.,maxside/max(h,w))
    return cv.resize(x,(max(1,round(w*r)),max(1,round(h*r))),interpolation=cv.INTER_AREA)
def pack(x):
    ok,b=cv.imencode('.webp',x,[cv.IMWRITE_WEBP_QUALITY,82])
    assert ok
    return 'data:image/webp;base64,'+base64.b64encode(b).decode()
def build():
    rows=[]
    paths=sorted(Path('examples').glob('*.json'),key=lambda p:(p.stem!='rider',p.stem))
    for f in paths:
        p=json.loads(f.read_text())
        img,_,pieces,(bg,*_)=render(p,audit=True)
        assert sha(encode(img))==p['sha']
        layers=[]
        for j,t in enumerate(p['layers']):
            im,mask,_,_=pieces[j]
            col=tone(im,mask,t,True,np.array(p['stats']['mean'],'f'))
            rgb=np.dstack([col,mask*255]).astype('uint8')
            w,h=t['rect'][2:]
            layers.append(dict(kind=t['kind'],source=t['source'],annotation=t['annotation'],group=t['group'],
                matched=t['matched'],start={k:t[k] for k in ('x','y','depth','extent')},w=w/max(w,h),h=h/max(w,h),img=pack(reduced(rgb,390))))
        credit='COCO annotations CC BY 4.0 · Photo adaptations CC BY-SA 2.0\n\n'+'\n\n'.join(str(q['image'])+' · '+q['author']+'\n'+q['url']+'\n'+q['license'] for q in p['credits'])
        if layers:rows.append(dict(name=f.stem,title=p['text'],sha=p['sha'],credit=credit,layers=layers,
                              bg=[v['id'] for v in p['backdrop']['sources']],finished=pack(reduced(img,680)),back=pack(np.clip(bg,0,255).astype('uint8'))))
    path=Path('studio-viewer.html')
    html=Path('studio.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
    path.write_text(html)
    with zipfile.ZipFile('studio.zip','w') as z:z.writestr(zipfile.ZipInfo('studio.html'),html.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':844},accept_downloads=True)
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(path.resolve().as_uri())
        page.wait_for_function("document.querySelector('#view').textContent==='Original print'")
        assert page.evaluate('document.body.scrollWidth<=390')
        page.click('#next');page.select_option('#scene','0')
        page.select_option('#layer','1');page.click('#hide');page.click('#hide')
        page.locator('#extent').press('ArrowLeft')
        assert page.locator('#view').inner_text().lower()=='live draft'
        page.locator('#extent').press('ArrowLeft')
        page.click('#top')
        with page.expect_download() as event:page.click('#save')
        assert event.value.suggested_filename=='rider-edit.json'
        q=json.loads(event.value.path().read_text())
        p=read('examples/rider')
        assert sha(encode(render(edit(p,q))))!=p['sha']
        page.click('#reset')
        assert page.locator('#view').inner_text().lower()=='original print'
        assert not errors,errors
        b.close()
    print('STUDIO',len(rows),Path('studio.zip').stat().st_size)
if __name__=='__main__':build()
