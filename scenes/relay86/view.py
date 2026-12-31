"""Rebuild three fully offline galleries. Verify all output hashes first."""
from plan import read,sha
from manifest import METHODS
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright
import io,base64,zipfile,shutil,json,sys

def build(g):
    ps=read('holdout' if g=='fresh' else g)
    methods=METHODS
    titles=[m.title() if m!='reference' else 'SANA-Sprint' for m in methods]
    scores={(v['method'],v['key']):v['rank'] for v in read(g+'_scores')}
    plans={}
    h=read(g+'_hashes')
    ids=set()
    for m in methods:
        if m=='reference':continue
        logs=read(g+'_'+m)
        plans[m]=logs
        for val in logs.values():
            if val.get('backdrop'):ids.update(v['id'] for v in val['backdrop']['sources'])
            for q in val['layers']:
                if 'figure' not in q:ids.update(q['images'])
    credits=[r for r in read('sources')+read('extra_sources') if r['image'] in ids]
    assert {r['image'] for r in credits}==ids
    width=248*len(methods)+16
    sel=list(range(0,len(ps),len(ps)//8))
    sheet=Image.new('RGB',(width,2310),'#f6f4ed')
    def label(x,y,t,n):ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for i,m in enumerate(titles):label(16+i*248,10,m,22)
    def case(p):
        i=p['index'];versions=[];thumbs=[]
        for j in [0,1]:
            k=f'{i:02d}-{j}'
            pics=[]
            for m in methods:
                directory=Path(g,m)
                b=(directory/(k+'.png')).read_bytes()
                assert sha(b)==h[m][k][0]
                with Image.open(io.BytesIO(b)) as im:
                    assert im.size==(1024,1024)
                    if not j and i in sel:thumbs.append(im.resize((232,232),Image.Resampling.LANCZOS))
                    f=io.BytesIO()
                    im.resize((178,178),Image.Resampling.LANCZOS).save(f,format='WEBP',quality=46)
                    pose=dict(links=plans[m][k]['links86'],backdrop=plans[m][k].get('backdrop'),binding=plans[m][k]['binding'],layers=[[l['kind'],l['x'],l['y'],l['extent']] for l in plans[m][k]['layers']],drawings=[[l['kind'],l['donors'],l['alpha'][:10],l.get('fusion'),l.get('selection')] for l in plans[m][k]['layers'] if 'figure' not in l],figures=[dict(xy=l['figure']['xy'],pattern=[r['annotation'] for r in l['figure'].get('patterns',[])]) for l in plans[m][k]['layers'] if 'figure' in l],changes=plans[m][k]['changes'],actions=[l['figure']['action'] for l in plans[m][k]['layers'] if 'action' in l.get('figure',{})],proposal=plans[m][k]['proposal'],frame=plans[m][k]['frame']) if m in plans else {}
                    pics.append([base64.b64encode(f.getvalue()).decode(),scores[m,k],pose])
            versions.append(dict(pics=pics))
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
    n=1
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
        if g=='focus':
            page.click('#flip')
            assert rows[1]['text'] in page.locator('h1').first.inner_text()
            page.click('#flip')
        page.click('#b')
        page.click('#joints')
        assert page.locator('canvas').count()==len(methods)
        assert rows[0]['text'] in page.locator('h1').first.inner_text()
        page.wait_for_function(f'document.images.length==={n*len(methods)} && Array.from(document.images).every(im=>im.naturalWidth===178)')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        browser.close()
    print(g,len(cases),Path(g+'.zip').stat().st_size,'VIEWER',flush=True)
if __name__=='__main__':
    for g in sys.argv[1:] or ['focus','natural','fresh']:build(g)