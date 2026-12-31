"""Build the portable browser inspector and exercise all its editing controls."""
from pivot import *
import shutil
from playwright.sync_api import sync_playwright
def encode_layer(data,m=None):
    if m is not None:
        data=np.dstack([rgbbyte(data),rgbbyte(m*255)])
    b=cv.imencode('.webp',data,[cv.IMWRITE_WEBP_QUALITY,79])[1]
    return base64.b64encode(b).decode()
def main():
    db=model();atlas=Atlas();W=Wardrobe()
    refs={r['image']:r for r in read('sources')+read('wardrobe')}
    plans=read('focus_pivot')
    rows=[];names=[]
    for item in read('focus'):
        if item['index']%2==0:names.append(item['props'][0].title())
        for j,seed in enumerate(item['seeds']):
            s,pic=program(db,atlas,W,item['text'],seed,'pivot')
            assert s['active']
            p,q=s['layers'];key=f"{item['index']:02d}-{j}"
            assert [z['rect'] for z in s['layers']]==[z['rect'] for z in plans[key]['layers']]
            a=W.shapes[str(p['person'])]
            points=(np.array(a['points'])-a['box'][:2])/a['box'][2:]
            if s['flip']:points[:,0]=1-points[:,0]
            imgs=[encode_layer(resize(background(s)[0],312))]
            for rgb,alpha in [W.person(p),pic]:
                if s['flip']:rgb=rgb[:,::-1];alpha=alpha[:,::-1]
                imgs.append(encode_layer(rgb,alpha))
            end=[v['rect'] for v in s['layers']]
            s['engine']='center'
            place(s,1.)
            center=[v['rect'] for v in s['layers']]
            place(s,0.)
            rows.append(dict(seed=seed,text=item['text'],imgs=imgs,points=points.round(5).tolist(),
                    ids=[p['source'],*q['images']],geometry=[p['geometry'],q['geometry']],
                    center=center,fit=s.get('fit'),start=[v['rect'] for v in s['layers']],end=end))
    payload=dict(rows=rows,names=names,refs={k:refs[k] for r in rows for k in r['ids']})
    doc=Path('workshop.html').read_text().replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'))
    f=Path('studio.html');f.write_text(doc)
    with zipfile.ZipFile('studio.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(f)
    print(len(rows),Path('studio.zip').stat().st_size)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':840})
        page.goto(f.resolve().as_uri())
        page.wait_for_selector('#art[data-case]')
        assert page.evaluate('document.body.scrollWidth<=390')
        def snap():return page.evaluate("document.getElementById('art').toDataURL()")
        a=snap();page.focus('#amount');page.keyboard.press('Home')
        assert snap()!=a
        page.click('#stand');page.wait_for_selector('#amount:disabled')
        page.click('#seedB');page.wait_for_selector('#seedB[aria-pressed=true]')
        page.click('#act');page.wait_for_selector('#amount:enabled')
        page.click('#center');assert '--engine center' in page.inner_text('#command')
        page.click('#snap');assert '--engine center' not in page.inner_text('#command')
        page.click('#owner');page.click('#flip');page.click('#reset')
        page.wait_for_selector('#seedA[aria-pressed=true]')
        assert snap()==a
        with page.expect_download() as t:page.click('#save')
        assert t.value.suggested_filename=='pivot.png'
        t.value.delete()
        page.set_viewport_size({'width':1250,'height':920})
        page.select_option('#pick','6')
        page.wait_for_function("document.querySelector('#art').dataset.case==='"+str(rows[24]['seed'])+"-0'")
        page.click('#joint')
        page.screenshot(path='studio.jpg',quality=87,full_page=True)
        b.close()
    print('VERIFIED')
if __name__=='__main__':main()
