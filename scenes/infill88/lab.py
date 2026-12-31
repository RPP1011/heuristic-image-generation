"""Render uniformly spaced cases from each damage type, with test-time inputs only."""
from challenge import read,observe,predict
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image,ImageDraw,ImageFont
import numpy as np,cv2 as cv,base64,json,zipfile,shutil

def build():
    records=read('recovery_rows');queries=read('challenge')
    catalog={q['image']:q for q in read('sources')+read('extra_sources')}
    sheet=Image.new('RGB',(1066,1532),'#f7f6ee')
    pen=ImageDraw.Draw(sheet)
    def label(x,y,s):pen.text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',15),fill='#173437')
    fields=['seen','close','single','vote','infill','truth']
    for j,title in enumerate(['Given','Closing','One match','Shape vote','Infill','Original']):label(13+j*175,10,title)
    rows=[]
    for i in range(24):
        mode=['band','edge','patch'][i%3]
        part=[q for q in records if q['mask']==mode]
        row=part[int((i//3+.5)*len(part)/8)]
        q=queries[row['example']]
        rgb,gt,u=observe(q,mode);v=gt&~u
        estimates,neighbors=predict(q['kind'],np.where(v[:,:,None],rgb,0),v,u,q['source'])
        assert neighbors==row['neighbors']
        base=np.full_like(rgb,(222,232,232));base[v]=rgb[v]
        images={'seen':base.copy(),'truth':base.copy()}
        images['seen'][u]=(150,204,251);images['truth'][gt]=rgb[gt]
        for m,(mask,color) in estimates.items():
            assert round(float((mask & gt).sum()/(mask|(gt&u)).sum()),6)==row['values'][m]['iou']
            images[m]=base.copy();images[m][mask]=color[mask]
        out={}
        if i%3==i//3%3:label(12,37+i//3*182,f"{i+1}    {q['kind']}   /   {mode}")
        for k,img in images.items():
            view=np.full((159,159,3),(222,232,232),np.uint8)
            h,w=img.shape[:2];y,x=(159-h)//2,(159-w)//2
            view[y:y+h,x:x+w]=img
            out[k]=base64.b64encode(cv.imencode('.png',view)[1]).decode()
            if i%3==i//3%3 and k in fields:
                sheet.paste(Image.fromarray(view[:,:,::-1]),(12+fields.index(k)*175,57+i//3*182))
        rows.append(dict(kind=q['kind'],mask=mode,images=out,source=q['source'],scores=row['values'],neighbors=neighbors,
            credits=[catalog[x] for x in [q['source']]+[n['source'] for n in neighbors]]))
    label(12,1507,'COCO CC BY 4.0  /  Photo adaptations CC BY-SA 2.0  /  Credits in lab.zip')
    sheet.save('recovery.jpg',quality=90)
    html=Path('lab.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
    f=Path('recovery.html');f.write_text(html)
    with zipfile.ZipFile('lab.zip','w') as z:z.writestr(zipfile.ZipInfo('recovery.html'),html,compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':820})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f.resolve().as_uri());page.click('#prev')
        assert page.input_value('#pick')=='23'
        page.click('#next');page.select_option('#model','mirror')
        page.fill('#range','10')
        page.wait_for_function('Array.from(document.images).every(x=>x.naturalWidth>0)')
        assert '90%' in page.locator('#overlay').get_attribute('style')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print('LAB',Path('lab.zip').stat().st_size)
if __name__=='__main__':build()
