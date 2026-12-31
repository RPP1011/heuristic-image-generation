"""Build an offline contact editor from exact portable rerenders."""
from pathlib import Path
import json,base64,copy,shutil
import cv2 as cv,numpy as np
from draw import Portable,replay
from stream import encode
from grip import points,restore,apply,prop_layer
from playwright.sync_api import sync_playwright
def build():
    data=[]
    for f in sorted(Path('examples').glob('*.json'),key=lambda f:(f.stem!='natural-02',f.name)):
        p=json.loads(f.read_text())
        g=p.get('grip')
        if not g:continue
        name=p['layers'][g['object']]['kind']
        if name.startswith('region'):name=json.loads(Path('names.json').read_text())[name[6:]][0]
        pose=points(p['layers'][g['actor']]['figure'])
        views=[]
        choices=[(role,i) for role in ('hand','foot','seat') for i in range(len(pose[role]))]
        for role,i in [('original',0),('model',0)]+choices:
            t=copy.deepcopy(p)
            lib=Portable(t);args=''
            if role=='original':
                restore(t);args=' --attach none'
            elif role!='model':
                apply(lib,t,'grip',role,g['actor'],g['object'],i)
                args=f" --attach {role} --actor {g['actor']} --prop {g['object']} --side {i}"
            z=replay(t)
            if role=='model':assert encode(z)==f.with_suffix('.png').read_bytes()
            if role=='original':assert encode(z)==Path('natural','joint',f.stem[-2:]+'-0.png').read_bytes()
            _,m,x,y=prop_layer(lib,t['layers'][g['object']])
            assert t['layers'][g['object']]['alpha71']==p['layers'][g['object']]['alpha71']
            u=t.get('grip')
            gap=None
            if u:
                tx,ty=pose[u['role']][u['side']]
                b,a=np.where(m>.5)
                gap=round(float(np.hypot(a+x-tx,b+y-ty).min()),3)
                assert gap<=2
            # Decode the exported PNG so that display color order agrees with replay.
            im=cv.imdecode(np.frombuffer(encode(z),np.uint8),cv.IMREAD_COLOR)
            buf=cv.imencode('.webp',cv.resize(im,(512,512),interpolation=cv.INTER_AREA),[cv.IMWRITE_WEBP_QUALITY,86])[1]
            views.append(dict(im=base64.b64encode(buf).decode(),args=args,role=u['role'] if u else None,gap=gap))
        credits='\n\n'.join(f"{r['title']} by {r['author']}\n{r['url']}\n{r['license']}" for r in p['credits'])
        d=g['decision']
        data.append(dict(file=f.name,name=name,views=views,text=p['text'],credits=credits,prob=d['posterior'],
            cues=[v['word'] for v in d['terms']],chosen=choices.index((g['role'],g['side'])),xy=np.vstack(list(pose.values())).tolist()))
        print(f,len(views),flush=True)
    assert len(data)==6
    dest=Path('studio.html')
    dest.write_text(Path('panel.html').read_text().replace('PAYLOAD',json.dumps(data,separators=(',',':')).replace('<','\\u003c')))
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':850})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_default_timeout(5000)
        page.goto(dest.resolve().as_uri())
        for j in range(len(data)):
            page.select_option('#pick',str(j))
            for i in range(7):
                page.locator('#controls button').nth(i).click()
                page.wait_for_function('document.images[0].complete && document.images[0].naturalWidth===512')
                assert page.evaluate('document.documentElement.scrollWidth<=390')
        page.click('#next');page.locator('.pin').first.click(force=True)
        assert '--side 0' in page.inner_text('#cmd')
        page.click('#marks');assert page.locator('.pin:visible').count()==0
        page.set_viewport_size({'width':1120,'height':930})
        page.reload();page.mouse.move(2,2)
        page.screenshot(path='studio.png',full_page=True)
        assert not errors,errors
        b.close()
    print('STUDIO')
if __name__=='__main__':build()
