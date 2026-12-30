"""Intervention checks on development prompts. Change a single color, preserving the seed."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import json,shutil,io
from playwright.sync_api import sync_playwright
from sample import generate

CASES=[
    ('A {} eyed dog panting as he walks by.',442461653,'eye'),
    ('A bicycle with {} wheels.',90485,'wheel'),
    ('A bottle with a {} cap and a green label.',1234,'cap'),
    ('A laptop with a {} screen.',34532,'screen'),
    ('A man with glasses sitting on a chair with a wiimote',317845,None),
    ('A woman sitting on a bench.',34523,None),
    ('A cat sitting on a chair.',23454,None)]
def main():
    result=[]
    page=Image.new('RGB',(1230,1372),'#f8f6f1')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,b=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#173331')
    label(23,16,'Change one word, keep the seed',30,True)
    label(23,63,'Development prompts  /  The white pixels show exactly where the two new images differ.',17)
    for j,name in enumerate(['Previous · blue','Combined · blue','Combined · red','Changed pixels']):
        label(22+302*j,97,name,18,True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        p.goto(Path('binding_studio.html').resolve().as_uri())
        p.wait_for_function("record && !document.getElementById('png').disabled")
        for i,(caption,seed,name) in enumerate(CASES):
            imgs=[]
            for mode in ('detail','joint'):
                before=[]
                for color in ('blue','red'):
                    data,r,_=generate(p,caption.format(color),seed,mode)
                    pic=Image.open(io.BytesIO(data)).convert('RGB')
                    imgs.append(pic)
                    before.append(r['plan'])
                changed=np.any(np.asarray(imgs[-2])!=np.asarray(imgs[-1]),axis=2)
                row=dict(text=caption,seed=seed,mode=mode,changed=int(changed.sum()))
                if name and mode=='joint':
                    e=next(e for e in before[0]['binding']['edits'] if e['part']==name)
                    assert e['pixels']>0 and changed.any()
                    assert before[0]['objects'][0]['box']==before[1]['objects'][0]['box']
                    row.update(texture_pixels=e['pixels'],part=name)
                if not name:
                    assert not changed.any()
                    if mode=='joint':assert before[0]['binding']['seat'].get('contact')
                result.append(row)
            if i<4:
                delta=Image.fromarray(np.uint8(changed)*255)
                for j,im in enumerate([imgs[0],imgs[2],imgs[3],delta]):
                    page.paste(im.resize((286,286),Image.Resampling.LANCZOS),(22+302*j,134+300*i))
        b.close()
    label(23,1341,'COCO photo adaptations · CC BY-SA 4.0 · See studio for source credits',14)
    page.save('interventions.jpg',quality=91)
    Path('interventions.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['mode'],r['changed']) for r in result])
if __name__=='__main__':main()
