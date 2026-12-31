"""Rebuild all previews with provenance and offline comparison."""
from plan import read,sha
from stream import ARMS
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright
import io,base64,zipfile,shutil,json,sys

def build(g):
    rows=read('holdout' if g=='fresh' else g)
    scores={(v['method'],v['key']):v['rank'] for v in read(g+'_scores')}
    plans=read(g+'_guided')
    h=read(g+'_hashes')
    methods=(*ARMS,'reference')
    shown=['donor','whole','stream','guided','stage','reference']
    names=read('names')
    sources=set()
    def title(c):return names[c[6:]][0] if c.startswith('region') else c
    sheet=Image.new('RGB',(1580,2430),'#f6f4ed')
    def label(x,y,t,n):ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for i,m in enumerate(shown):label(18+i*260,10,"SANA-Sprint" if m=="reference" else m.title(),22)
    every=len(rows)//8
    def case(p):
        i=p['index'];versions=[];thumbs=[]
        for j in [0,1]:
            k=f'{i:02d}-{j}'
            pics=[]
            for m in methods:
                b=Path(g,m,k+'.png').read_bytes()
                assert sha(b)==h[m][k][0]
                with Image.open(io.BytesIO(b)) as im:
                    assert im.size==(1024,1024)
                    if not j and i%every==0 and m in shown:thumbs.append(im.resize((248,248),Image.Resampling.LANCZOS))
                    f=io.BytesIO()
                    im.resize((168,168),Image.Resampling.LANCZOS).save(f,format='WEBP',quality=49)
                    pics.append([base64.b64encode(f.getvalue()).decode(),scores[m,k]])
            versions.append(dict(pics=pics,layers=[[title(q['kind']),q['donors'],ev['matches']] for q,ev in zip(plans[k]['layers'],plans[k]['evidence'])]))
        return dict(text=p['text'],versions=versions),thumbs
    cases=[]
    with ThreadPoolExecutor(4) as pool:
        for i,(r,thumbs) in enumerate(pool.map(case,rows)):
            cases.append(r)
            if thumbs:
                y=50+i//every*294
                t=r['text']
                label(18,y,t if len(t)<=135 else t[:133]+'…',14)
                for j,im in enumerate(thumbs):sheet.paste(im,(18+260*j,y+26))
    for m in ARMS:
        for row in read(g+'_'+m).values():
            for l in row['layers']:sources.update(l['images'])
    credits=[c for c in read('sources')+read('extra_sources') if c['image'] in sources]
    assert {c['image'] for c in credits}==sources
    label(18,2390,'Seed A · COCO and LVIS CC BY 4.0 · Heuristic artwork CC BY-SA 2.0 · See viewer for credits',14)
    sheet.save(g+'.jpg',quality=87)
    doc=Path('view.html').read_text().replace('SETNAME',g.upper()).replace('PAYLOAD',
        json.dumps(dict(rows=cases,credits=credits),separators=(',',':')).replace('<',r'\u003c'))
    Path(g+'-viewer.html').write_text(doc)
    with zipfile.ZipFile(g+'.zip','w') as z:z.writestr(zipfile.ZipInfo('viewer.html',date_time=(2020,1,1,0,0,0)),doc.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True,viewport={'width':390,'height':860})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(Path(g+'-viewer.html').resolve().as_uri())
        page.click('#prev')
        assert page.input_value('#pick')==str(len(rows)-1)
        page.click('#next')
        page.click('#b')
        assert page.inner_text('h1')==rows[0]['text']
        page.wait_for_function('document.images.length===10 && Array.from(document.images).every(im=>im.naturalWidth===168)')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        browser.close()
    print(g,len(cases),Path(g+'.zip').stat().st_size,'VIEWER',flush=True)
if __name__=='__main__':
    for g in sys.argv[1:] or ['fresh','focus']:build(g)