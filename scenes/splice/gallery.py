"""Verify image hashes and build a compact offline viewer for the replication."""
import io,json,base64,hashlib,zipfile,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from report import read

HTML="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Splice · 96 prompts</title><style>
body{background:#f6f4ed;color:#163e3c;font:16px/1.5 system-ui;margin:auto;padding:2vw;max-width:1240px}
header,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:22px}h2{font-size:clamp(18px,2vw,25px);font-weight:500}
button,select{font:inherit;cursor:pointer;padding:.4em .8em;border:1px solid #9eb2aa;border-radius:7px;background:white;color:inherit}
select{width:100%;margin:10px 0 0}button[aria-pressed=true]{background:#15574d;color:white}
section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:16px}
img{width:100%;display:block;margin:.6em 0;border-radius:4px}figure{margin:0}small,footer{font-size:14px;color:#3c605a}footer{margin-top:1.5em}
a{color:inherit}summary{cursor:pointer}#credits{overflow-wrap:anywhere}
@media(max-width:700px){section{grid-template-columns:1fr}}
</style>
<header><h1>Splice · Holdout review</h1>
<nav><button id=back>Previous</button><button id=next>Next</button><button id=a>Seed A</button><button id=b>Seed B</button></nav></header>
<select id=pick aria-label="Choose prompt"></select>
<h2 id=text></h2>
<p id=meta></p><section id=grid></section>
<footer>256 px previews of verified 1024 × 1024 renders. Rank is the position of the prompt among all 96 captions by CLIP similarity. Use the arrow keys to navigate. Press space to switch seeds.
<p>Adapted from COCO and Quick, Draw! annotations, CC BY 4.0. Photographs cropped, masked, warped, quantized, blended and recolored under CC BY 2.0. Reference images by one-step SANA-Sprint.</p>
<details><summary>Photo credits</summary><div id=credits></div></details></footer>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id);
let i=6,j=0;
data.rows.forEach((row,k)=>el('pick').add(new Option((k+1)+' · '+row.text,k)));
for(const s of data.credits){
 const p=document.createElement('div');p.textContent=s.title+' — '+s.author+' · '+s.url+' · '+s.license;el('credits').append(p)
}
function show(){
 const r=data.rows[i];el('text').textContent=r.text;el('pick').value=i;
 el('meta').textContent=(i+1)+' / 96 · '+(r.group==='parti'?'PartiPrompts · '+r.category:'COCO')+' · seed '+r.seeds[j]+(r.active[j]?' · subject assembled from parts':' · no fitted cuts');
 el('a').setAttribute('aria-pressed',j===0);el('b').setAttribute('aria-pressed',j===1);
 el('grid').replaceChildren();
 r.pics[j].forEach(([src,rank],k)=>{
  const f=document.createElement('figure'),t=document.createElement('strong'),img=new Image(),s=document.createElement('small');
  t.textContent=['Clarity','Straight cut','Splice','Three sources','SANA-Sprint'][k];
  img.src='data:image/webp;base64,'+src;img.alt=t.textContent+' for '+r.text;s.textContent='Caption rank '+rank+' / 96';
  f.append(t,img,s);el('grid').append(f)
 })
}
el('pick').onchange=()=>{i=+el('pick').value;show()};
el('back').onclick=()=>{i=(i+95)%96;show()};el('next').onclick=()=>{i=(i+1)%96;show()};
el('a').onclick=()=>{j=0;show()};el('b').onclick=()=>{j=1;show()};
document.onkeydown=e=>{
 if(['SELECT','BUTTON','SUMMARY'].includes(e.target.tagName))return;
 if(e.key==='ArrowLeft')el('back').click();
 if(e.key==='ArrowRight')el('next').click();
 if(e.key===' '){e.preventDefault();j=1-j;show()}
};
show()</script></html>"""

def build():
    rows=read('holdout')
    hashes=read('fresh_hashes')
    scores={(r['method'],r['key']):r['rank'] for r in read('fresh_scores')}
    names=['chroma','straight','splice','triple','reference']
    indices=[6,35,48,80,86]
    sheet=Image.new('RGB',(1360,1630),'#f6f4ed')
    d=ImageDraw.Draw(sheet)
    def label(x,y,t,n=18):
        d.text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#163e3c')
    for col,title in enumerate(['Clarity','Straight cut','Splice','Three sources','SANA-Sprint']):label(20+267*col,16,title,22)
    for p in rows:
        p['pics']=[];p['active']=[]
        i=p['index']
        for j in (0,1):
            key=f'{i:02d}-{j}'
            pics=[]
            p['active'].append(hashes['chroma'][key][1])
            for col,m in enumerate(names):
                path=Path('fresh',m,key+'.png')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[m][key][0]
                with Image.open(path) as im:pic=im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
                if not j and i in indices:
                    y=65+303*indices.index(i)
                    if not col:label(20,y,p['text'])
                    sheet.paste(pic,(20+267*col,y+34))
                buffer=io.BytesIO()
                pic.save(buffer,format='WEBP',quality=79)
                pics.append([base64.b64encode(buffer.getvalue()).decode(),scores[m,key]])
            p['pics'].append(pics)
    label(20,1594,'Selected first seeds · COCO and Quick, Draw! CC BY 4.0 · Photos CC BY 2.0 · See gallery for credits',15)
    sheet.save('comparison.jpg',quality=86)
    credits=[s for group in read('../fusion/sources').values() for v in group for s in v['sources']]
    credits.extend(s for group in read('../habitat/sources').values() for s in group)
    html=HTML.replace('PAYLOAD',json.dumps(dict(rows=rows,credits=credits),separators=(',',':')).replace('<',r'\u003c'))
    Path('gallery.html').write_text(html)
    with zipfile.ZipFile('gallery.zip','w') as z:
        z.writestr(zipfile.ZipInfo('gallery.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(len(html),hashlib.sha256(html.encode()).hexdigest())
def test():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('gallery.html').resolve().as_uri())
        page.select_option('#pick','0');page.click('#back');page.click('#b')
        assert page.locator('#pick option').count()==96 and page.input_value('#pick')=='95'
        page.wait_for_function('document.images.length===5 && Array.from(document.images).every(im=>im.naturalWidth===256)')
        page.set_viewport_size({'width':390,'height':840})
        page.select_option('#pick','44')
        assert page.evaluate('document.body.scrollWidth<=390')
        b.close()
    print('DONE')
if __name__=='__main__':build();test()
