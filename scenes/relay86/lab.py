"""Build an offline source inspector from the recorded plans and verified PNGs."""
from pathlib import Path
from plan import read,sha
from relay import bank
import numpy as np
import io,base64,json,shutil,zipfile
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright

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
EDGES=[(0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),(1,7),(2,8),(7,8),(7,9),(8,10),(9,11),(10,12)]
def observation(link):
    im=Image.new('RGB',(300,300),'#143533')
    if not link:return im
    b=bank();j=link['row'];z=b.x[j]
    assert b.keys[j,:3].tolist()==link['source']
    mask=np.unpackbits(b.bits[j]).reshape(32,32)
    xy=z[:26].reshape(13,2);v=z[27:29];d=z[29]
    bounds=np.vstack([xy,v-d*.54,v+d*.54])
    center=(bounds.min(0)+bounds.max(0))/2
    size=254/max(np.ptp(bounds,0))
    project=lambda pts:np.rint((pts-center)*size+150).astype(int)
    shape=Image.fromarray(mask*255)
    w=max(1,round(d*size*32/30))
    at=project(v)-w//2
    im.paste((249,176,96),tuple(at)+(at[0]+w,at[1]+w),shape.resize((w,w),Image.Resampling.BILINEAR))
    pts=project(xy).tolist()
    draw=ImageDraw.Draw(im)
    for i,j in EDGES:draw.line([tuple(pts[i]),tuple(pts[j])],fill='#dafef6',width=4)
    for x,y in pts:draw.ellipse((x-4,y-4,x+4,y+4),fill='#41c6c0')
    return im
def build():
    ps,hh,edits=map(read,['focus','focus_hashes','edits'])
    names=['folio','pose','paired','aligned','relay']
    plans={m:read('focus_'+m) for m in names}
    credits={r['image']:r for r in read('sources')+read('extra_sources')}
    rows=[]
    sheet=Image.new('RGB',(1230,1518),'#f7f5ee')
    def label(x,y,t,s=18):
        ImageDraw.Draw(sheet).text((x,y),t,fill='#143734',font=ImageFont.truetype('DejaVuSans-Bold.ttf',s))
    for j,title in enumerate(['Observation','Folio','Pose','Paired','Relay','SANA-Sprint']):label(16+201*j,12,title,21)
    for i in range(0,64,2):
        row=dict(title=ps[i]['text'],other=ps[i+1]['text'],versions=[])
        for seed in (0,1):
            k=f'{i:02d}-{seed}';key=f'{i+1:02d}-{seed}'
            p=plans['relay'][k];q=plans['relay'][key]
            ids={s['id'] for t in [p,q] for s in t['backdrop']['sources']}
            ids.update(x for t in [p,q] for l in t['layers'] if 'figure' not in l for x in l['images'])
            obs=p['links86'][0] if p['links86'] else None
            pics=[observation(obs)]
            for m in names+['reference']:
                pics.append(photo('focus/'+m,k,hh[m][k][0]))
            assert hh['relay'][k][0]==edits[k]['sha']
            pics.append(photo('locked/focus/edit',key,edits[key]['sha']))
            pics.append(photo('focus/relay',key,hh['relay'][key][0]))
            def geometry(plan):
                return dict(figures=[l['figure']['xy'] for l in plan['layers'] if 'figure' in l],
                    props=[[l[t] for t in ('x','y','extent')] for l in plan['layers'] if 'figure' not in l])
            row['versions'].append(dict(seed=p['seed'],key=k,link=obs,credits=[credits[n] for n in sorted(ids)],
                geom=[geometry(plans[m][k]) for m in names],same=edits[k]['sha']==edits[key]['sha'],
                pics=[pack(im,292) for im in pics]))
            if i%10==0 and i<60 and not seed:
                y=50+239*(i//10)
                label(16,y,k+'    '+row['title'])
                for j,t in enumerate([0,1,2,3,5,6]):
                    sheet.paste(pics[t].resize((188,188),Image.Resampling.LANCZOS),(16+j*201,y+28))
        rows.append(row)
    label(16,1483,'Every fifth pair, first seed   /   COCO and LVIS annotations CC BY 4.0   /   Adaptations CC BY-SA 2.0   /   Credits in lab.zip',15)
    sheet.save('interact.jpg',quality=90)
    path=Path('lab-viewer.html')
    s=Path('lab.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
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
        page.click('#overlay');page.click('#pose')
        assert page.locator('#selected').inner_text()=='Pose'
        page.select_option('#pick','31')
        page.wait_for_function('Array.from(document.images).every(x=>x.naturalWidth>0)')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print(Path('lab.zip').stat().st_size,'tested')
if __name__=='__main__':build()
