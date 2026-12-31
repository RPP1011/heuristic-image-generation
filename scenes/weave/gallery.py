"""Render all previews and a fixed contact sheet with source attribution."""
from plan import *
from PIL import Image,ImageDraw,ImageFont
import io,base64,shutil
NAMES={'tandem':'Tandem','bag':'Bag','weave':'Weave','reference':'SANA-Sprint','retrieval':'Retrieval','guide':'Guide','small':'Small','relay':'Relay'}
def make():
    H=read('fresh_hashes')
    assert set(H)==set(NAMES)
    picks=read('picks')
    indices=[2,7,22,46,50,67,74,91]
    sheets={'examples':['tandem','weave','relay','reference'],'ablation':['retrieval','guide','weave','small']}
    def label(s,x,y,t,n):ImageDraw.Draw(s).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    canvases={}
    for name,methods in sheets.items():
        s=Image.new('RGB',(1110,len(indices)*309+93),'#f6f4ed')
        for j,m in enumerate(methods):label(s,18+272*j,12,NAMES[m],21)
        canvases[name]=s
    traces={m:read(m+'_trace') for m in ['weave','bag','relay']}
    rows=[]
    for i,p in enumerate(read('holdout')):
        row=dict(group='Broad test',text=p['text'],labels=list(NAMES.values()),pics=[],notes=[])
        rows.append(row)
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            ids=traces['weave'][k]['ids']
            picks0=choose(picks[i]['phrase'],seed)
            assert ids==[t['image'] for t in picks0]
            row['notes'].append('Seed '+str(seed)+' · Guide terms · '+(', '.join(picks0[0]['matches']) or 'No match')+' · Texture IDs '+str(ids[1:]))
            pics=[]
            for m in NAMES:
                raw=Path('fresh',m,k+'.png').read_bytes()
                assert sha(raw)==H[m][k][0]
                with Image.open(io.BytesIO(raw)) as im:
                    assert im.size==(1024,1024)
                    rgb=im.convert('RGB')
                if j==0 and i in indices:
                    thumb=rgb.resize((256,256),Image.Resampling.LANCZOS)
                    y=52+indices.index(i)*309
                    for name,methods in sheets.items():
                        if m not in methods:continue
                        col=methods.index(m)
                        s=canvases[name]
                        if col==0:
                            t=p['text']
                            label(s,18,y,t if len(t)<=104 else t[:103]+'…',15)
                        s.paste(thumb,(18+272*col,y+30))
                buf=io.BytesIO()
                rgb.resize((208,208),Image.Resampling.LANCZOS).save(buf,format='WEBP',quality=56)
                note={'tandem':'Earlier renderer','reference':'One step','retrieval':'Source '+str(ids[0]),'guide':'128 px · no bands',
                      'bag':'Source '+str(traces['bag'][k]['ids'][0]),'relay':'New setting' if traces['relay'][k]['levels'][0]['applied'] else 'Weave fallback',
                      'small':'32 px · five bands','weave':'128 px · three bands'}[m]
                pics.append([base64.b64encode(buf.getvalue()).decode(),note])
            row['pics'].append(pics)
    for name,s in canvases.items():
        label(s,18,s.height-34,'Seed A · COCO and Quick, Draw! CC BY 4.0 · Photos BY and BY-SA 2.0 · Credits in gallery',14)
        s.save(name+'.jpg',quality=84)
    refs=read('../actors/actor_credits')
    credits=read('credits')
    credits.extend(s for group in read('../fusion/sources').values() for v in group for s in v['sources'])
    credits.extend(s for group in read('../habitat/sources').values() for s in group)
    for k,r in refs.items():
        credits.append(dict(title=k+' · '+r['title'],author=r['author'],url=r['url'],license='https://creativecommons.org/licenses/'+('by' if r['license']==4 else 'by-sa')+'/2.0/'))
    template=Path('gallery.html').read_text()
    assert template.count('PAYLOAD')==1
    html=template.replace('PAYLOAD',json.dumps(dict(rows=rows,credits=credits),separators=(',',':')).replace('<',r'\u003c'))
    Path('compare.html').write_text(html)
    with zipfile.ZipFile('gallery.zip','w') as z:z.writestr('gallery.html',html.encode(),compress_type=zipfile.ZIP_DEFLATED)
    print('bytes',Path('gallery.zip').stat().st_size)
def test():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':860})
        page.goto(Path('compare.html').resolve().as_uri())
        page.click('#prev')
        assert page.input_value('#pick')=='95'
        page.select_option('#pick','14')
        page.click('#b');page.click('#next')
        assert page.inner_text('#prompt')==read('holdout')[15]['text']
        page.wait_for_function('document.images.length===8 && Array.from(document.images).every(im=>im.naturalWidth===208)')
        assert page.evaluate('document.body.scrollWidth<=390')
        b.close()
    print('GALLERY')
if __name__=='__main__':make();test()
