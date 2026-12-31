"""Build an offline source inspector from the recorded plans and verified PNGs."""
from pathlib import Path
from plan import read,sha
from atmosphere import synthesize
import numpy as np
import io,base64,json,shutil,zipfile
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
colors=['#087b8a','#eb9241','#8c61cb','#b7cb4b']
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
    ps,plans,hh,fixed=map(read,['focus','focus_stage','focus_hashes','fixed_rows'])
    credits={r['image']:r for r in read('sources')+read('extra_sources')}
    rows=[]
    pal=np.array([list(bytes.fromhex(c[1:])) for c in colors])
    sheet=Image.new('RGB',(1230,1518),'#f7f5ee')
    def label(x,y,t,s=18):
        ImageDraw.Draw(sheet).text((x,y),t,fill='#143734',font=ImageFont.truetype('DejaVuSans-Bold.ttf',s))
    for j,title in enumerate(['Source 1','Source 2','Source 3','Source 4','Blend','Stage']):label(16+201*j,12,title,21)
    for i in range(0,64,2):
        row=dict(title=ps[i]['text'],other=ps[i+1]['text'],versions=[])
        for seed in (0,1):
            k=f'{i:02d}-{seed}';p=plans[k]
            v=p['backdrop']
            blend,layers,gap,coarse,stats=synthesize(p,True)
            assert stats==v['stats']
            ids={s['id'] for s in v['sources']}
            ids.update(a for q in p['layers'] if 'figure' not in q for a in q['images'])
            masked=[rgb(np.where((gap[j]<.5)[:,:,None],layer,[227,235,239])) for j,layer in enumerate(layers)]
            a=photo('focus/ground',k,hh['ground'][k][0])
            b=photo('focus/stage',k,hh['stage'][k][0])
            weight=Image.fromarray(np.einsum('ihw,ic->hwc',coarse,pal).astype('uint8'))
            pics=[a,b,rgb(blend),weight]
            for offset in (0,1):
                key=f'{i+offset:02d}-{seed}'
                ids.update(fixed[key]['ids'])
                pics.append(photo('locked/focus/fixed',key,fixed[key]['sha']))
            assert fixed[k]['ids']==[s['id'] for s in v['sources']]
            row['versions'].append(dict(seed=p['seed'],key=k,info=v,credits=[credits[n] for n in sorted(ids)],
                changed=fixed[f'{i+1:02d}-{seed}']['ids'],pics=[pack(im,280) for im in pics]+[pack(im,156) for im in masked]))
            if i%10==0 and i<60 and not seed:
                y=50+239*(i//10)
                label(16,y,k+'    '+row['title'])
                for j,im in enumerate(masked+pics[2:3]+[b]):
                    sheet.paste(im.resize((188,188),Image.Resampling.LANCZOS),(16+j*201,y+28))
        rows.append(row)
    label(16,1483,'Every fifth pair, first seed   /   Pale regions were masked   /   Adaptations CC BY-SA 2.0   /   Credits in lab.zip',15)
    sheet.save('sources.jpg',quality=90)
    path=Path('lab-viewer.html')
    s=Path('lab.html').read_text().replace('PAYLOAD',json.dumps(dict(rows=rows,colors=colors),separators=(',',':')).replace('<',r'\u003c'))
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
        page.select_option('#pick','31')
        page.wait_for_function('Array.from(document.images).every(x=>x.naturalWidth>0)')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print(Path('lab.zip').stat().st_size,'tested')
if __name__=='__main__':build()
