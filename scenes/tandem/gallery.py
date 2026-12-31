"""Verify image hashes and build a compact offline viewer for the replication."""
import io,json,base64,hashlib,zipfile,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from report import read

HTML="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Tandem · 240 prompts</title><style>
body{background:#f6f4ed;color:#163e3c;font:16px/1.5 system-ui;margin:auto;padding:2vw;max-width:1240px}
header,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:22px}h2{font-size:clamp(18px,2vw,25px);font-weight:500}
button,select{font:inherit;cursor:pointer;padding:.4em .8em;border:1px solid #9eb2aa;border-radius:7px;background:white;color:inherit}
select{width:100%;margin:10px 0 0}button[aria-pressed=true]{background:#15574d;color:white}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:16px}
img{width:100%;display:block;margin:.6em 0;border-radius:4px}figure{margin:0}small,footer{font-size:14px;color:#3c605a}footer{margin-top:1.5em}
a{color:inherit}summary{cursor:pointer}#credits{overflow-wrap:anywhere}
@media(max-width:700px){section{grid-template-columns:1fr}}
</style>
<header><h1>Tandem · Holdout review</h1>
<nav><button id=back>Previous</button><button id=next>Next</button><button id=a>Seed A</button><button id=b>Seed B</button></nav></header>
<select id=pick aria-label="Choose prompt"></select>
<button id=pair>Switch action</button><h2 id=text></h2>
<p id=meta></p><section id=grid></section>
<footer>Switch action toggles the paired caption while keeping the seed fixed. The gap is the closest distance between the two detected masks in units of detected person height. 240 px previews of verified 1024 × 1024 renders. Rank is the prompt’s CLIP position within each test set. The focus test tracks people and the other labels named in their prompts. Use the arrow keys to navigate. Press space to switch seeds.
<p>Adapted from COCO and Quick, Draw! annotations, CC BY 4.0. Photographs cropped, masked, warped, quantized, blended and recolored under CC BY 2.0. Figure adaptations where indicated are shared under CC BY-SA 2.0. Reference images by one-step SANA-Sprint.</p>
<details><summary>Photo credits</summary><div id=credits></div></details></footer>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id);
let i=0,j=0;
data.rows.forEach((row,k)=>el('pick').add(new Option((k+1)+' · '+row.group+' · '+row.text,k)));
for(const s of data.credits){
 const p=document.createElement('div');p.textContent=s.title+' — '+s.author+' · '+s.url+' · '+s.license;el('credits').append(p)
}
function show(){
 const r=data.rows[i];el('text').textContent=r.text;el('pick').value=i;
 el('meta').textContent=(i+1)+' / '+data.rows.length+' · '+r.group+' · seed '+r.seeds[j]+(r.active[j]?' · interaction plan':' · original plan');
 el('a').setAttribute('aria-pressed',j===0);el('b').setAttribute('aria-pressed',j===1);
 el('pair').hidden=i>=96;el('grid').replaceChildren();
 r.pics[j].forEach(([src,rank,credit,pose],k)=>{
  const f=document.createElement('figure'),t=document.createElement('strong'),img=new Image(),s=document.createElement('small');
  t.textContent=r.labels[k];
  img.src='data:image/webp;base64,'+src;img.alt=t.textContent+' for '+r.text;s.textContent='Caption rank '+rank+' / '+r.n+(credit?' · '+credit:'');
  const holder=document.createElement('div');holder.style.cssText='position:relative;line-height:0';img.style.margin='0';holder.append(img);
  f.append(t,holder,s);el('grid').append(f)
 })
}
el('pair').onclick=()=>{i=i^1;show()};el('pick').onchange=()=>{i=+el('pick').value;show()};
el('back').onclick=()=>{i=(i+data.rows.length-1)%data.rows.length;show()};el('next').onclick=()=>{i=(i+1)%data.rows.length;show()};
el('a').onclick=()=>{j=0;show()};el('b').onclick=()=>{j=1;show()};
document.onkeydown=e=>{
 if(['SELECT','BUTTON','SUMMARY'].includes(e.target.tagName))return;
 if(e.key==='ArrowLeft')el('back').click();
 if(e.key==='ArrowRight')el('next').click();
 if(e.key===' '){e.preventDefault();j=1-j;show()}
};
show()</script></html>"""

def build():
    rows=[]
    groups=[('focus','focus','Action pairs'),('fresh','holdout','Broad test'),('natural','natural','Natural interactions')]
    cols={'tailor':'Tailor','apart':'Apart','tandem':'Tandem','reference':'SANA-Sprint'}
    gap=read('proximity')
    refs=read('../actors/actor_credits')
    total=0
    def make_sheet(names,n):
        s=Image.new('RGB',(30+258*len(names),100+288*n),'#f6f4ed')
        for col,m in enumerate(names):label(s,17+258*col,13,cols[m],21)
        return s
    def label(s,x,y,t,n=16):ImageDraw.Draw(s).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#163e3c')
    for group,manifest,title in groups:
        traces=read(group+'_trace')
        ps=read(manifest)
        hashes=read(group+'_hashes')
        scores={(r['method'],r['key']):r['rank'] for r in read(group+'_scores')}
        names=[m for m in cols if m in hashes]
        indices={'focus':[0,1,12,13,36,37,60,61],'fresh':[0,16,32,48,64,80],'natural':[0,8,16,24,32,40]}[group]
        sheet=make_sheet(names,len(indices))
        for p in ps:
            i=p['index']
            row=dict(text=p['text'],seeds=p['seeds'],group=title,n=len(ps),labels=[cols[m] for m in names],active=[],pics=[])
            for j in (0,1):
                key=f'{i:02d}-{j}'
                pics=[]
                row['active'].append(hashes['tandem'][key][1])
                for col,m in enumerate(names):
                    path=Path(group,m,key+'.png')
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[m][key][0]
                    with Image.open(path) as im:pic=im.convert('RGB').resize((240,240),Image.Resampling.LANCZOS)
                    if not j and i in indices:
                        y=58+288*indices.index(i)
                        if not col:
                            t=p['text']
                            label(sheet,17,y,t if len(t)<76 else t[:71]+'…',15)
                        sheet.paste(pic,(17+258*col,y+31))
                    buffer=io.BytesIO()
                    pic.save(buffer,format='WEBP',quality=68)
                    tr=traces.get(m,{}).get(key,{})
                    notes=[]
                    if group=='focus':
                        dist=gap[m+'/'+key]['distance']
                        notes.append('gap %.3f'%dist if dist is not None else 'incomplete detection')
                    if tr.get('active'):notes.append('layout '+str(tr['source']))
                    if tr.get('actors'):notes.append('actor '+str(tr['actors'][0]))
                    pics.append([base64.b64encode(buffer.getvalue()).decode(),scores[m,key], ' · '.join(notes)])
                    total+=1
                row['pics'].append(pics)
            rows.append(row)
        label(sheet,17,sheet.height-38,'Seed A · COCO / Quick, Draw! CC BY 4.0 · Photos BY and BY-SA 2.0 · See gallery',14)
        sheet.save(group+'.jpg',quality=84)
    assert total==1632
    credits=[s for group in read('../fusion/sources').values() for v in group for s in v['sources']]
    credits.extend(s for group in read('../habitat/sources').values() for s in group)
    for k,r in refs.items():
        credits.append(dict(title=k+' · '+r['title'],author=r['author'],url=r['url'],license='https://creativecommons.org/licenses/'+('by' if r['license']==4 else 'by-sa')+'/2.0/'))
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
        assert page.locator('#pick option').count()==240 and page.input_value('#pick')=='239'
        page.wait_for_function('document.images.length===3 && Array.from(document.images).every(im=>im.naturalWidth===240)')
        page.set_viewport_size({'width':390,'height':840})
        page.select_option('#pick','44')
        page.wait_for_function('document.images.length===4 && Array.from(document.images).every(im=>im.naturalWidth===240)')
        page.select_option('#pick','2');page.click('#pair')
        assert page.input_value('#pick')=='3'
        assert page.evaluate('document.body.scrollWidth<=390')
        b.close()
    print('DONE')
if __name__=='__main__':
    build()
    test()
