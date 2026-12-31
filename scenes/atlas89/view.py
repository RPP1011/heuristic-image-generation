"""Auditable browsing of every main or confirmation output, with offline tests."""
import json,io,zipfile,base64,shutil,sys
from pathlib import Path
from plan import read,sha
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright

def build(g):
    meta=read('holdout' if g=='fresh' else g)
    names=['atlas','reference','infill','lexical','shuffled','visual']+([] if g=='confirm' else ['route','hybrid'])
    scores={(r['key'],r['method']):r['rank'] for r in read(g+'_scores')}
    logs={m:read(g+'_'+m) for m in names if m!='reference'}
    credits={t['image']:t for t in read('sources')+read('extra_sources')}
    hh=read(g+'_hashes');used=set();rows=[]
    selected=list(range(0,len(meta),len(meta)//8))
    sheet=Image.new('RGB',(14+230*len(names),2135),'#f4f1e9')
    painter=ImageDraw.Draw(sheet)
    def label(x,y,s,size):painter.text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#193531')
    def title(m):return 'SANA-Sprint' if m=='reference' else m.title()
    for j,m in enumerate(names):label(14+j*230,10,title(m),20)
    for i,q in enumerate(meta):
        row=dict(title=q['text'],draws=[])
        for j,seed in enumerate(q['seeds']):
            k=f'{i:02d}-{j}'
            ids=set()
            for plans in logs.values():
                p=plans[k];ids.update(p['sources']);ids.update(t['id'] for t in (p.get('backdrop') or {}).get('sources',[]))
                ids.update(v['id'] for v in p.get('atlas',{}).get('sources',[]))
                ids.update(d['source'] for l in p['layers'] for d in l.get('neighbors',[]))
            used.update(ids)
            plan=logs['atlas'][k]
            r=dict(seed=seed,images=[],ids=sorted(ids),plan={t:plan[t] for t in ['atlas','stats','sha']})
            if i in selected and not j:
                y=46+selected.index(i)*257
                label(14,y,q['text'][:max(45,len(names)*23)],14)
            for a,m in enumerate(names):
                b=Path(g,m,k+'.png').read_bytes()
                assert sha(b)==hh[m][k][0]
                im=Image.open(io.BytesIO(b)).convert('RGB')
                if i in selected and not j:sheet.paste(im.resize((218,218),Image.Resampling.LANCZOS),(14+a*230,y+24))
                w=238 if a<2 else 144
                buf=io.BytesIO();im.resize((w,w),Image.Resampling.LANCZOS).save(buf,format='WEBP',quality=62)
                r['images'].append([title(m),scores[k,m],base64.b64encode(buf.getvalue()).decode()])
            row['draws'].append(r)
        rows.append(row)
    label(14,2108,'Seed A  /  COCO CC BY 4.0  /  Adaptations CC BY-SA 2.0  /  Credits in viewer',13)
    sheet.save(g+'.jpg',quality=87)
    data=json.dumps(dict(rows=rows,group=g,credits={i:credits[i] for i in sorted(used)}),separators=(',',':')).replace('<',r'\u003c')
    html=Path('view.html').read_text().replace('PAYLOAD',data)
    path=Path(g+'-viewer.html');path.write_text(html)
    with zipfile.ZipFile(g+'.zip','w') as z:z.writestr(zipfile.ZipInfo('viewer.html'),html.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':820})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(path.resolve().as_uri());page.click('#prev')
        assert page.input_value('#pick')==str(len(meta)-1)
        page.click('#next');page.click('#seed')
        page.wait_for_function(f'document.images.length==={len(names)} && Array.from(document.images).every(x=>x.naturalWidth>0)')
        assert page.locator('h1').inner_text()==meta[0]['text']
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print(g,len(rows),Path(g+'.zip').stat().st_size,'VIEWER',flush=True)
if __name__=='__main__':
    for g in sys.argv[1:] or ('focus','natural','fresh','confirm'):build(g)
