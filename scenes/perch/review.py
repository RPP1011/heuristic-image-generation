"""Build or score a randomized offline comparison. No votes are supplied."""
from pathlib import Path
import json,io,sys,hashlib,zipfile,shutil,base64,tempfile
from report import interval,read
import numpy as np

def build(full=False):
    from PIL import Image
    hashes=read('fresh_hashes')
    name='full' if full else 'review'
    size='1024 px originals' if full else '256 px previews'
    def write(k,b):z.writestr(zipfile.ZipInfo(k,(2020,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(name+'.zip','w') as z:
        rows=[]
        for p in read('holdout'):
            row=[p['text']]
            i=p['index']
            for m in ['perch','reference']:
                images=[]
                for j in [0,1]:
                    k=f'{i:02d}-{j}'
                    b=Path('fresh',m,k+'.png').read_bytes()
                    assert hashlib.sha256(b).hexdigest()==hashes[m][k][0]
                    im=Image.open(io.BytesIO(b)).convert('RGB')
                    assert im.size==(1024,1024)
                    if full:
                        # Uniform encoding and opaque filenames.
                        s=io.BytesIO()
                        im.save(s,format='PNG',compress_level=1)
                        path='images/'+hashes[m][k][0]+'.png'
                        write(path,s.getvalue())
                    else:
                        s=io.BytesIO()
                        im.resize((256,256),Image.Resampling.LANCZOS).save(s,format='WEBP',quality=82)
                        path='data:image/webp;base64,'+base64.b64encode(s.getvalue()).decode()
                    images.append(path)
                row.append(images)
            rows.append(row)
        html=Path('review.html.in').read_text().replace('REVIEW_SIZE',size).replace(
            'REVIEW_DATA',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
        write('review.html',html)
        for f in ['fusion','habitat']:write(f+'-sources.json',Path('../'+f+'/sources.json').read_bytes())
        write('credits.txt','Illustrations adapted from Quick, Draw! and COCO (CC BY 4.0). Masked, recolored and composited photographs (CC BY 2.0) credited in both JSON files. Reference by SANA-Sprint.')
    print(name,'verified 384 files',flush=True)

def score(f):
    s=json.loads(Path(f).read_text())
    assert s['version']==1 and s['size'] in ['256 px previews','1024 px originals']
    assert sorted(s['order'])==list(range(96))
    side=np.array(s['side'])
    v=np.array(s['votes'])
    assert v.shape==(96,4) and side.shape==(96,)
    assert np.isin(side,[0,1]).all() and np.isin(v,[0,1,2,3]).all(),'Use a completed rating file'
    assert side[:48].sum()==side[48:].sum()==24
    print(s['size'],'single session, 96 prompts')
    for key,x in zip(['quality','detail','composition','diversity'],v.T):
        usable=x!=3
        # Tie counts as half a vote. Unsure removes a prompt only for this item.
        y=np.where(x==1,.5,(x==2*side).astype(float))
        print(key,'A/B decoded to Perch wins, reference wins, ties, unsure',
              int(sum(x==2*side)),int(sum(x==2*(1-side))),int(sum(x==1)),int(sum(x==3)))
        if usable.any():print('Perch preference and prompt interval',interval(y[usable],np.arange(96)[usable],True))

def test():
    from playwright.sync_api import sync_playwright
    with tempfile.TemporaryDirectory() as folder,sync_playwright() as pw:
        with zipfile.ZipFile('review.zip') as z:z.extract('review.html',folder)
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        p.goto(Path(folder,'review.html').as_uri())
        p.wait_for_function('Array.from(document.querySelectorAll("section img")).every(i=>i.naturalWidth===256)')
        assert p.is_disabled('#next') and p.locator('section img').count()==4
        p.locator('section img').first.click()
        p.locator('#zoom img').click()
        for k in range(4):p.locator('.bar').nth(k).locator('button').nth(k).click()
        p.click('#next')
        assert p.is_disabled('#next')
        with p.expect_download() as ev:p.click('#save')
        f=Path(folder,'sample.json')
        ev.value.save_as(f)
        p.reload()
        p.set_input_files('#file',str(f))
        p.wait_for_function('document.getElementById("done").textContent==="1 rated"')
        p.click('#back')
        assert p.locator('[aria-pressed=true]').count()==4
        p.set_viewport_size({'width':390,'height':850})
        assert p.evaluate('document.body.scrollWidth<=390')
        b.close()
    print('zoom, completion gating, save and restore, mobile layout passed')

if __name__=='__main__':
    if '--score' in sys.argv:score(sys.argv[-1])
    elif '--full' in sys.argv:build(True)
    else:build();test()
