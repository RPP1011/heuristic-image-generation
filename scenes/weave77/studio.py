"""Trace fine detail back to contributing photos on six portable programs."""
from draw import *
from weave import registered,reconstruct,cv
from playwright.sync_api import sync_playwright
import shutil
def picture(rgb,inside,quality=82):
    b=np.where(inside[:,:,None],rgb,[230,237,241]).clip(0,255).round().astype('uint8')
    return base64.b64encode(cv.imencode('.webp',b,[cv.IMWRITE_WEBP_QUALITY,quality])[1]).decode()

def make(file,layer):
    p=json.loads(file.read_text());q=p['layers'][layer];op=q['quilt']
    bank=Portable(p);tiles,mask,prior=registered(bank,q)
    colors=np.array([[178,112,11],[61,119,224],[126,56,148]],'f')
    out={}
    for rule in ARMS[1:]:
        a,w,trace=reconstruct(tiles,mask,prior,{**op,'method':rule})
        view=np.einsum('nhw,nc->hwc',w,colors[:len(w)])
        out[rule]=dict(pic=picture(a,mask),map=picture(view,mask,95),
                shares=w[:,mask].mean(1,dtype='d').round(4).tolist(),order=trace.get('order',[]))
    r=out['weave']
    assert np.max(abs(np.array(r['shares'])-q['coverage']))<.001
    previews=[]
    for coef in (-1.5,-.75,0,.75,1.5):
        alt={**op,'coeff':[coef]+op['coeff'][1:]}
        t,m,u=registered(bank,{**q,'quilt':alt})
        img,_,_=reconstruct(t,m,u,alt)
        previews.append(picture(img,m))
    return dict(name=q['kind'],prompt=p['text'],file=file.name,layer=layer,op=op,
        styles=out,previews=previews,inputs=[picture(t,mask) for t in tiles],
        support=[picture(cv.applyColorMap((u*255).clip(0,255).astype('uint8'),cv.COLORMAP_VIRIDIS),mask) for u in prior])
def main():
    rows=[];credits={}
    for f in sorted(Path('examples').glob('*.json')):
        p=json.loads(f.read_text())
        for v in p['credits']:credits[v['image']]=v
        for j,q in enumerate(p['layers']):
            if 'quilt' in q:rows.append(make(f,j))
    data=json.dumps(dict(rows=rows,credits=list(credits.values())),separators=(',',':')).replace('<',r'\u003c')
    path=Path('studio.html')
    path.write_text(Path('studio.template').read_text().replace('PAYLOAD',data))
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True,viewport={'width':390,'height':830})
        errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
        p.goto(path.resolve().as_uri())
        for i,row in enumerate(rows):
            p.select_option('#object',str(i))
            assert p.locator('#tiles img').count()==len(row['inputs'])
            assert p.evaluate('document.body.scrollWidth<=390')
        p.select_option('#style','anchor')
        p.click('#reliability')
        p.locator('#shape').evaluate("el=>{el.value=1;el.dispatchEvent(new Event('input'))}")
        assert '--axis 0 -0.75' in p.locator('code').inner_text()
        p.click('#reset')
        p.select_option('#object','0')
        p.set_viewport_size({'width':1024,'height':850})
        p.wait_for_function("Array.from(document.images).every(t=>t.naturalWidth===192)")
        assert not errors,errors
        p.screenshot(path='studio.jpg',quality=88,full_page=True)
        b.close()
    print('STUDIO',len(rows),path.stat().st_size)
if __name__=='__main__':main()
