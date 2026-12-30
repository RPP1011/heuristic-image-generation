"""Re-render the first four stable pairs for credits and verify them against the intervention."""
import hashlib,json,shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from sample import generate

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    q=Path('stable')
    hashes={t['key']:t['sha256'] for t in map(json.loads,(q/'traces.jsonl').read_text().splitlines())}
    page=Image.new('RGB',(1600,1376),'#f8f7f1')
    pen=ImageDraw.Draw(page)
    def label(x,y,text,size=19,b=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
        pen.text((x,y),text,font=font,fill='#173c38')
    label(28,16,'Change the color, keep the scene',29,True)
    for i,m in enumerate(['Combined','Stable color edits','SANA-Sprint']):
        label(28+524*i,72,m,22,True)
    credits={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        p.goto(Path('relief_studio.html').resolve().as_uri())
        p.wait_for_function("record && !document.getElementById('png').disabled")
        for i in range(8):
            t=prompts[i];key=f'{i:02d}-0'
            png,record,_=generate(p,t['text'],t['seeds'][0],'stable')
            assert hashlib.sha256(png).hexdigest()==hashes[key]
            credits[key]=dict(caption=t['text'],sources=record['sources'])
            y=110+303*(i//2)
            if not i%2:label(28,y,t['text']+'    /    '+prompts[i+1]['text'],18)
            for j,m in enumerate(['joint','stable','reference']):
                f=(q if m=='stable' else Path('.'))/'out'/m/(key+'.png')
                with Image.open(f) as im:
                    page.paste(im.convert('RGB').resize((246,246),Image.Resampling.LANCZOS),
                        (28+j*524+(i%2)*251,y+32))
        b.close()
    label(28,1334,'First four pairs, first seed. COCO adaptations under CC BY-SA 4.0. See contrast_credits.json and the study viewer.',17)
    page.save('contrasts.jpg',quality=88)
    Path('contrast_credits.json').write_text(json.dumps(credits,indent=2)+'\n')
if __name__=='__main__':main()
