"""Package all paired previews with the actual dynamic programming paths."""
from weave import *
import base64,shutil
def build():
    def thumb(img):
        a=cv.resize(img,(232,232),interpolation=cv.INTER_AREA)
        return base64.b64encode(cv.imencode('.webp',pixels(a),[cv.IMWRITE_WEBP_QUALITY,58])[1]).decode()
    traces=read('extra/cut_trace')
    files=[('extra/','cut'),('solo/','solo'),('','weave'),('','reference')]
    H={m:read(d+'fresh_hashes')[m] for d,m in files}
    rows=[]
    for i,r in enumerate(read('holdout')):
        row={'text':r['text'],'pics':[]}
        for j,seed in enumerate(r['seeds']):
            k=f'{i:02d}-{j}'
            ids=traces[k]['ids']
            note=traces[k]['levels'][0]
            pics=[thumb(guide(image(ids[note[role]]),256,seed)) for role in ['left','right']]
            for d,m in files:
                raw=Path(d,'fresh',m,k+'.png').read_bytes()
                assert sha(raw)==H[m][k][0]
                pics.append(thumb(cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)))
            row['pics'].append(dict(ids=ids,info=note,images=pics))
        rows.append(row)
    payload=dict(rows=rows,credits={v['image']:v for v in read('credits')})
    html=Path('boundary.html').read_text().replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'))
    Path('viewer.html').write_text(html)
    with zipfile.ZipFile('boundary.zip','w') as z:z.writestr('viewer.html',html.encode(),compress_type=zipfile.ZIP_DEFLATED)
def test():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True,viewport={'width':390,'height':820})
        p.goto(Path('viewer.html').resolve().as_uri())
        p.select_option('#row','92')
        p.click('#next');p.click('#seed')
        assert p.locator('svg').count()==3
        p.click('#line')
        assert p.locator('svg').count()==0
        assert p.inner_text('#prompt')==read('holdout')[93]['text']
        p.wait_for_function('document.images.length===6 && Array.from(document.images).every(im=>im.naturalWidth===232)')
        assert p.evaluate('document.body.scrollWidth<=390')
        b.close()
    print('VERIFIED',Path('boundary.zip').stat().st_size)
if __name__=='__main__':build();test()
