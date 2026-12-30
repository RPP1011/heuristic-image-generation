"""All 40 class-fitted programs under identical framing, ordered by greedy selection."""
import json,base64,io,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
from raster import JS
from prompts import VOCAB
def main():
    data=json.loads(Path('furniture.json').read_text())
    page=Image.new('RGB',(1500,1104),'#f8f6f1')
    g=ImageDraw.Draw(page)
    def text(x,y,t,n=18,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        g.text((x,y),t,font=font,fill='#173331')
    text(30,20,'What did the furniture grammar learn?',34,True)
    text(30,71,'Each row shows all eight fitted prototypes. Every shape uses the same square frame and wood color.',20)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        p.add_script_tag(content="function supportModel(db){return {draw:p=>db.furnitureLayer(p,0,x=>x)}}")
        p.add_script_tag(path='furniture.js')
        p.evaluate("bank=>{window.test=furnitureModel({furniture:bank})}",data)
        for j,name in enumerate(VOCAB):
            y=124+193*j
            g.line((30,y-8,1470,y-8),fill='#bcc6bf')
            text(30,y+68,name.capitalize(),17,True)
            for i,q in enumerate(data[name]):
                pic=Image.open(io.BytesIO(base64.b64decode(p.evaluate(JS,[name,i])))).convert('RGBA')
                x=174+i*163
                pic=pic.resize((155,155),Image.Resampling.LANCZOS)
                page.paste(pic,(x,y),pic)
                text(x+45,y+150,'#'+str(q['index']),15)
        b.close()
    page.save('atlas.jpg',quality=90)
if __name__=='__main__':main()
