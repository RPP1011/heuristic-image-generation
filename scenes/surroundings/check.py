"""Change one surface at a time, leaving the text, seed and object program fixed."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,shutil,hashlib,io
from PIL import Image,ImageDraw,ImageFont
from sample import generate

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    cases=[('wood','wall'),('rug','wall'),('wood','brick'),('wood','window')]
    page=Image.new('RGB',(1340,1510),'#f9f6ef')
    pen=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        pen.text((x,y),s,font=font,fill='#173334')
    label(20,16,'Same plan, different surfaces',30,True)
    label(20,62,'First four subjects at the first seed   /   1024 × 1024 renders',19)
    for j,(floor,back) in enumerate(cases):label(20+j*327,109,floor.capitalize()+' · '+back,19,True)
    logs=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        p.goto(Path('surface_studio.html').resolve().as_uri())
        p.wait_for_function("record && !document.getElementById('png').disabled")
        p.evaluate('db.prompts=[]')
        for i,r in enumerate(prompts[:32:2]):
            for j,seed in enumerate(r['seeds']):
                row=dict(text=r['subject']+'.',seed=seed,draws=[])
                for k,(floor,back) in enumerate(cases):
                    p.evaluate("([f,a])=>{document.getElementById('floor').value=f;document.getElementById('back').value=a}",[floor,back])
                    png,record,_=generate(p,row['text'],seed,'fitted')
                    plan=record['plan'];s=plan.pop('surfaces');w=plan.pop('world')
                    assert s['floor']==floor and s['back']==back
                    if k==0:
                        original=plan;row['raster']=w['raster'];row['sources']=record['sources']
                    assert original==plan and w['raster']==row['raster']
                    row['draws'].append([floor,back,hashlib.sha256(png).hexdigest()])
                    if i<4 and not j:
                        im=Image.open(io.BytesIO(png)).convert('RGB')
                        page.paste(im.resize((317,317),Image.Resampling.LANCZOS),(20+327*k,147+332*i))
                assert len({v[2] for v in row['draws']})==4
                logs.append(row)
        b.close()
    label(20,1474,'COCO photo adaptations · CC BY-SA 4.0 · Sources and seeds in checks.json',15)
    page.save('edits.jpg',quality=86)
    Path('checks.json').write_text(json.dumps(logs,separators=(',',':'))+'\n')
    print(len(logs),'matched content tests, four distinct PNGs each')
if __name__=='__main__':main()
