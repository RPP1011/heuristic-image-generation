"""Build an offline source inspector from the recorded plans and verified PNGs."""
from pathlib import Path
from plan import read,sha
from pigment import synthesize
import numpy as np
import io,base64,json,shutil,zipfile
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright

def rgb(arr):
    return Image.fromarray(np.clip(arr[:,:,::-1],0,255).astype('uint8'))
def pack(im,size):
    buf=io.BytesIO()
    im.resize((size,size),Image.Resampling.LANCZOS).save(buf,format='WEBP',quality=65)
    return base64.b64encode(buf.getvalue()).decode()
def photo(root,k,digest):
    b=(Path(root)/(k+'.png')).read_bytes()
    assert sha(b)==digest
    return Image.open(io.BytesIO(b)).convert('RGB')
def build():
    ps,plans,hh,swap=map(read,['focus','focus_folio','focus_hashes','exchange_rows'])
    credits={r['image']:r for r in read('sources')+read('extra_sources')}
    rows=[]
    sheet=Image.new('RGB',(1230,1518),'#f7f5ee')
    def label(x,y,t,s=18):
        ImageDraw.Draw(sheet).text((x,y),t,fill='#143734',font=ImageFont.truetype('DejaVuSans-Bold.ttf',s))
    for j,title in enumerate(['Masked scene','Region','Fitted','Folio','Swap only','Replanned']):label(16+201*j,12,title,21)
    for i in range(0,64,2):
        row=dict(title=ps[i]['text'],other=ps[i+1]['text'],versions=[])
        for seed in (0,1):
            k=f'{i:02d}-{seed}';key=f'{i+1:02d}-{seed}'
            p=plans[k];v=p['backdrop']
            blend,a,b,ma,mb,mix,stats=synthesize(p)
            assert stats==v['stats']
            ids=set(swap[key]['images'])
            for q in (p,plans[key]):
                ids.update(s['id'] for s in q['backdrop']['sources'])
                ids.update(a for l in q['layers'] if 'figure' not in l for a in l['images'])
            def masked(layer,mask):return rgb(np.where((mask>.5)[:,:,None],layer,[227,235,239]))
            pics=[masked(a,ma),masked(b,mb),rgb(blend)]
            for m in ['region','fitted','folio']:
                pics.append(photo('focus/'+m,k,hh[m][k][0]))
            assert hh['folio'][k][0]==swap[k]['sha']
            pics.append(photo('exchange/focus/swap',key,swap[key]['sha']))
            pics.append(photo('focus/folio',key,hh['folio'][key][0]))
            row['versions'].append(dict(seed=p['seed'],key=k,info=v,credits=[credits[n] for n in sorted(ids)],
                orig=swap[k],other=swap[key],pics=[pack(im,252 if j<3 else 304) for j,im in enumerate(pics)]))
            if i%10==0 and i<60 and not seed:
                y=50+239*(i//10)
                label(16,y,k+'    '+row['title']+'    /    '+row['other'])
                for j,im in enumerate([pics[0]]+pics[3:]):
                    sheet.paste(im.resize((188,188),Image.Resampling.LANCZOS),(16+j*201,y+28))
        rows.append(row)
    label(16,1483,'Every fifth pair, first seed   /   Pale regions were masked   /   Adaptations CC BY-SA 2.0   /   Credits in lab.zip',15)
    sheet.save('sources.jpg',quality=90)
    path=Path('lab-viewer.html')
    s=Path('lab.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
    path.write_text(s)
    with zipfile.ZipFile('lab.zip','w') as z:z.writestr(zipfile.ZipInfo('lab.html'),s.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':820})
        errors=[];page.on('pageerror',lambda err:errors.append(str(err)))
        page.goto(path.resolve().as_uri())
        assert page.locator('option').count()==32
        page.click('#next');page.click('#seed');page.click('#mode')
        assert page.locator('#title').inner_text()==rows[1]['other']
        page.click('#fit');page.click('#light')
        page.select_option('#pick','31')
        page.wait_for_function('Array.from(document.images).every(x=>x.naturalWidth>0)')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print(Path('lab.zip').stat().st_size,'tested')
if __name__=='__main__':build()
