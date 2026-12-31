"""Build and test an offline surface and layout inspector from the replay examples."""
import base64,json,shutil
from pathlib import Path
import cv2 as cv,numpy as np
from draw import Portable,replay
from alloy import material
from stream import encode
from depth import arrange_depth
from playwright.sync_api import sync_playwright

def pic(z):
    ok,b=cv.imencode('.webp',np.clip(z,0,255).astype('uint8'),[cv.IMWRITE_WEBP_QUALITY,86])
    assert ok
    return base64.b64encode(b).decode()

def readscene(f):
    return pic(cv.resize(cv.imread(str(f)),(448,448),interpolation=cv.INTER_AREA))

def main():
    names=json.loads(Path('names.json').read_text())
    def label(q):
        kind=q['kind']
        return names.get(kind.removeprefix('region'),[kind])[0] if kind.startswith('region') else kind
    scenes={};items=[]
    for f in sorted(Path('examples').glob('*.json'),key=lambda f:(f.stem!='natural-06',f.name)):
        p=json.loads(f.read_text())
        g,i=f.stem.split('-')
        k=i+'-0.png'
        lib=Portable(p)
        credits={r['image']:r for r in p['credits']}
        def credit(r):
            return f"{r['title']} by {r['author']}\n{r['url']}\n{r['license']}"
        for j,q in enumerate(p['layers']):
            if 'fusion' not in q:continue
            z,m,x,y,w=material(lib,q)
            t=q['fusion']['share']
            colors=w[:,:,None]*[113,106,9]+(1-w[:,:,None])*[34,63,170]
            panels=[pic(np.where(m[:,:,None],v,[225,231,233])) for v in (x,y,t*x+(1-t)*y,colors,z)]
            labels='\n\n'.join(name+' · '+credit(credits[num]) for name,num in zip('AB',q['images']))
            labels+='\n\nFull scene sources\n\n'+'\n\n'.join(map(credit,p['credits']))
            items.append(dict(name=label(q),layer=j,file=f.name,panels=panels,credit=labels,
                              ownership=round(float(w[m].mean())*100),shape=round(100*q['fusion']['shape'])))
        views=[readscene(Path(g,arm,k)) for arm in ('alloy','joint')]
        assert encode(replay(p))==Path(g,'joint',k).read_bytes()
        info=p['framing']
        layout=', '.join(r['key'].replace('|',' + ')+f" ({r['n']} examples)" for r in info['links'])
        layout=(layout or 'No paired placement prior')+f" · {info['blend']:.0%} learned placement before framing."
        depth=None
        if arrange_depth(lib,p):
            depth=dict(p['depth'])
            depth['end']=[label(p['layers'][i]) for i in depth['end']]
            path=Path('order',g,'depth',k)
            assert encode(replay(p))==path.read_bytes()
            views.append(readscene(path))
        scenes[f.name]=dict(views=views,text=p['text'],layout=layout,depth=depth)
    assert len(scenes)==6 and set(scenes)=={v['file'] for v in items}
    data=json.dumps(dict(items=items,scenes=scenes),separators=(',',':')).replace('<','\\u003c')
    out=Path('inspector.html')
    out.write_text(Path('studio.html').read_text().replace('PAYLOAD',data))
    print(len(scenes),'scenes',len(items),'objects')
    with sync_playwright() as app:
        browser=app.chromium.launch(executable_path=shutil.which('chromium-headless-shell'),args=['--no-sandbox'])
        page=browser.new_page(offline=True,viewport={'width':390,'height':860})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_default_timeout(3000)
        page.goto(out.resolve().as_uri())
        page.locator('#modes button').last.click()
        assert '--depth' in page.inner_text('#cli')
        page.click('#next');page.click('#prev')
        page.locator('#choices button').first.click()
        page.locator('#wipe').press('Home')
        assert '100%' in page.eval_on_selector('#front','img=>img.style.clipPath')
        page.locator('#modes button').first.click()
        assert '--restore-layout' in page.inner_text('#cli')
        for i in range(len(items)):
            page.select_option('#pick',str(i))
            page.wait_for_function('document.images.length===7 && [...document.images].every(i=>i.complete && i.naturalWidth>0)')
            assert page.evaluate('document.documentElement.scrollWidth')<=390
        page.set_viewport_size({'width':1150,'height':1000})
        page.reload()
        page.locator('#modes button').last.click()
        page.wait_for_function('[...document.images].every(i=>i.complete && i.naturalWidth>0)')
        page.screenshot(path='studio.png',full_page=True)
        assert not errors,errors
        browser.close()
    print('STUDIO OK')

if __name__=='__main__':main()
