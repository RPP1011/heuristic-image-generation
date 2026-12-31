"""Rebuild the two complete offline galleries. Verify every PNG including the ablations."""
from plan import *
from PIL import Image,ImageFont,ImageDraw
from concurrent.futures import ThreadPoolExecutor
import io,base64,shutil
from functools import lru_cache
NAMES={'press':'Press','splice':'Splice','stage':'Stage','reference':'SANA-Sprint','single':'Single source','blend':'Averaged','straight':'Straight cut','words':'Words'}
def build(prefix):
    confirm=False
    short=list(NAMES)
    shown=short[:4]
    H=read('fresh_hashes')
    raw=read('fresh_scores')
    scores={(v['method'],v['key']):v['rank'] for v in raw}
    ps=read('holdout')
    D=read('stage_plans')
    assert set(short)==set(H)
    indices=[2,14,26,38,50,62,74,86]
    sheet=Image.new('RGB',(26+260*len(shown),295*len(indices)+93),'#f6f4ed')
    def label(x,y,t,n):ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for j,m in enumerate(shown):label(15+j*260,10,NAMES[m],21)
    def worker(p):
        i=p['index']
        row=dict(group='Broad test',text=p['text'],labels=[NAMES[m] for m in short],pics=[],notes=[])
        thumbs={}
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            assert D[k]['seed']==seed
            row['notes'].append('Stage · Seed '+str(seed)+' · '+D[k]['setting']+' · '+(', '.join(t['kind']+' / view '+str(t['view']+1) for t in D[k]['layers']) or 'No foreground'))
            pics=[]
            for m in short:
                data=Path(prefix,'fresh',m,k+'.png').read_bytes()
                assert sha(data)==H[m][k][0]
                with Image.open(io.BytesIO(data)) as im:
                    assert im.size==(1024,1024)
                    rgb=im.convert('RGB')
                if not j and m in shown and i in indices:thumbs[m]=rgb.resize((242,242),Image.Resampling.LANCZOS)
                buf=io.BytesIO()
                rgb.resize((208,208),Image.Resampling.LANCZOS).save(buf,format='WEBP',quality=52)
                pics.append([base64.b64encode(buf.getvalue()).decode(),'Rank '+str(scores[m,k])+' of 96'])
            row['pics'].append(pics)
        return row,thumbs
    rows=[]
    with ThreadPoolExecutor(5) as pool:
        for i,(row,thumbs) in enumerate(pool.map(worker,ps)):
            rows.append(row)
            if i in indices:
                y=50+295*indices.index(i)
                title=row['text']
                if len(title)>30*len(shown)-9:title=title[:30*len(shown)-11]+'…'
                label(15,y,title,14)
                for j,m in enumerate(shown):sheet.paste(thumbs[m],(15+j*260,y+27))
    label(15,sheet.height-33,'Seed A · COCO CC BY 4.0 · Photos BY / BY-SA 2.0 · Full credits in gallery',14)
    name='confirm' if confirm else 'gallery'
    sheet.save(name+'.jpg',quality=84)
    credits=read('sources')
    doc=Path('gallery.html').read_text().replace('SERIES','TEST SET').replace('PAYLOAD',json.dumps(dict(rows=rows,credits=credits),separators=(',',':')).replace('<',r'\u003c'))
    with zipfile.ZipFile(name+'.zip','w') as z:z.writestr('gallery.html',doc.encode(),compress_type=zipfile.ZIP_DEFLATED)
    Path('viewer.html').write_text(doc)
    print(name,Path(name+'.zip').stat().st_size)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':860})
        page.goto(Path('viewer.html').resolve().as_uri())
        page.click('#prev')
        assert page.input_value('#pick')=='95'
        page.select_option('#pick','14')
        page.click('#b');page.click('#next')
        assert page.inner_text('#prompt')==ps[15]['text']
        page.wait_for_function('document.images.length==='+str(len(short))+' && Array.from(document.images).every(im=>im.naturalWidth===208)')
        assert page.evaluate('document.body.scrollWidth<=390')
        b.close()
    print(name,'GALLERY')
if __name__=='__main__':
    import sys
    build('')
