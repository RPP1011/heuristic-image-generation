"""Rebuild three fully offline galleries. Verify all output hashes first."""
from plan import read,sha
from scope import ARMS
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright
import io,base64,zipfile,shutil,json,sys

def build(g):
    ps=read('holdout' if g=='fresh' else g)
    paired=g in ('contrast','confirm')
    methods=list(ARMS)+(['space','reference'] if paired else [])
    titles=[m.title() if m!='reference' else 'SANA-Sprint' for m in methods]
    scores={(v['method'],v['key']):v['rank'] for v in read(g+'_scores')+(read('space_scores') if g=='contrast' else [])}
    plans=read(g+'_link')
    h=read(g+'_hashes')
    ids=set()
    for m in methods:
        if m=='reference':continue
        logs=read(g+'_'+m)
        if m=='space':h[m]={k:[v['sha']] for k,v in logs.items()}
        for val in logs.values():
            for q in val['layers']:ids.update(q['images'])
    credits=[r for r in read('sources')+read('extra_sources') if r['image'] in ids]
    assert {r['image'] for r in credits}==ids
    width=248*len(methods)+16
    sel=[0,1,8,9,16,17,24,25] if g=='confirm' else [0,1,16,17,32,33,48,49] if paired else list(range(0,96,12))
    sheet=Image.new('RGB',(width,2310),'#f6f4ed')
    def label(x,y,t,n):ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for i,m in enumerate(titles):label(16+i*248,10,m,22)
    def case(p):
        i=p['index'];versions=[];thumbs=[]
        for j in [0,1]:
            k=f'{i:02d}-{j}'
            pics=[]
            for m in methods:
                directory=Path('spacing/focus/space') if m=='space' and g=='contrast' else Path(g,m)
                b=(directory/(k+'.png')).read_bytes()
                assert sha(b)==h[m][k][0]
                with Image.open(io.BytesIO(b)) as im:
                    assert im.size==(1024,1024)
                    if not j and i in sel:thumbs.append(im.resize((232,232),Image.Resampling.LANCZOS))
                    f=io.BytesIO()
                    im.resize((208,208),Image.Resampling.LANCZOS).save(f,format='WEBP',quality=65)
                    pics.append([base64.b64encode(f.getvalue()).decode(),scores[m,k]])
            row=plans[k]
            trace=[p['text']]
            for l,t in zip(row['layers'],row['terms']):
                trace.append(f"{t} · {l['tone'] or 'original'} · IDs {l['donors']} · center {l['x']:.2f}, {l['y']:.2f}")
            op=row['operator']
            if op:
                trace.append(f"{op['token']} · {op['base']} family observations · {op['n']} for this pair · parameters {op['params']}")
            versions.append(dict(pics=pics,trace='\n'.join(trace)))
        return dict(text=p['text'],versions=versions),thumbs
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for i,(r,thumbs) in enumerate(pool.map(case,ps)):
            rows.append(r)
            if thumbs:
                y=48+sel.index(i)*278
                t=r['text']
                label(16,y,t if len(t)<=108 else t[:106]+'…',14)
                for j,im in enumerate(thumbs):sheet.paste(im,(16+248*j,y+24))
    label(16,2270,'Seed A · COCO and LVIS CC BY 4.0 · Heuristic artwork CC BY-SA 2.0 · Credits in viewer',13)
    sheet.save(g+'.jpg',quality=88)
    n=1 if g=='fresh' else 2
    cases=[rows[i:i+n] for i in range(0,len(rows),n)]
    doc=Path('view.html').read_text().replace('SETNAME',g.upper()).replace('PAYLOAD',
        json.dumps(dict(rows=cases,credits=credits,size=len(rows),methods=titles),separators=(',',':')).replace('<',r'\u003c'))
    Path(g+'-viewer.html').write_text(doc)
    with zipfile.ZipFile(g+'.zip','w') as z:z.writestr(zipfile.ZipInfo('viewer.html',date_time=(2020,1,1,0,0,0)),doc.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=browser.new_page(offline=True,viewport={'width':390,'height':860})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(Path(g+'-viewer.html').resolve().as_uri())
        page.click('#prev')
        assert page.input_value('#pick')==str(len(cases)-1)
        page.click('#next')
        page.click('#b')
        assert rows[0]['text'] in page.locator('h1').first.inner_text()
        page.wait_for_function(f'document.images.length==={n*len(methods)} && Array.from(document.images).every(im=>im.naturalWidth===208)')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        browser.close()
    print(g,len(cases),Path(g+'.zip').stat().st_size,'VIEWER',flush=True)
if __name__=='__main__':
    for g in sys.argv[1:] or ['contrast','focus','fresh','confirm']:build(g)