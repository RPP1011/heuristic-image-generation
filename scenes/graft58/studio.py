"""Build and browser-test the inspectable vocabulary without network access."""
from graft import *
from splice import synth
from plan import Counter
from playwright.sync_api import sync_playwright
import base64,shutil,zipfile
def webp(rgb,m,ratio,n):
    size=(max(2,round(n*min(1,ratio))),max(2,round(n*min(1,1/ratio))))
    picture=np.dstack([rgbbyte(rgb),rgbbyte(m*255)])
    image=cv.resize(picture,size,interpolation=cv.INTER_AREA)
    return base64.b64encode(cv.imencode('.webp',image,[cv.IMWRITE_WEBP_QUALITY,65])[1]).decode()
def main():
    E=Engine('named')
    records=read('audit')['groups']
    evidence=read('evidence')
    items=[]
    for i,(key,record) in enumerate(sorted(records.items(),key=lambda pair:int(pair[0]))):
        kind='region'+key
        row=prepare(E.ext,E.atlas,kind,8139)['layers'][0]
        rgb,m,_=synth(E.atlas,row,'straight')
        pic=webp(rgb,m,row['ratio'],148)
        view=E.atlas.db[kind][0]
        sources=[]
        for ann in row['donors']:
            raw,mask=E.atlas.get(ann)
            rec=view['samples'][str(ann)]
            sources.append(dict(pic=webp(raw,mask,rec['ratio'],96),image=rec['image'],id=ann-100000000))
        items.append(dict(id=int(key),sources=sources,pic=pic,ratio=round(row['ratio'],3),
            fraction=row['fraction'],mirror=row['mirror'],reflect=row['reflect'],**record,**evidence[key]))
        if i%150==0:print(i,flush=True)
    refs={r['image']:r for r in read('extra_sources')}
    payload=dict(items=items,refs=refs)
    raw=Path('studio.html').read_text().replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'))
    path=Path('vocabulary.html')
    path.write_text(raw)
    with zipfile.ZipFile('studio.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(path)
    print(Path('studio.zip').stat().st_size,flush=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True,viewport={'width':390,'height':820})
        p.goto(path.resolve().as_uri())
        p.wait_for_function("document.images.length===3 && [...document.images].every(x=>x.naturalWidth)")
        assert p.evaluate('document.body.scrollWidth<=390')
        p.click('#show');assert p.is_visible('#answer')
        p.click('#next');assert not p.is_visible('#answer')
        p.select_option('#which','none')
        assert p.locator('#pick option').count()==sum(not x['inferred'] for x in items)
        p.fill('#filter','qzxqzxqzx')
        assert p.is_visible('#empty')
        p.click('#reset')
        p.select_option('#which','match')
        assert p.locator('#pick option').count()==sum(bool(x['matched']) for x in items)
        p.set_viewport_size({'width':1180,'height':840})
        p.click('#show')
        p.wait_for_function("document.images.length===3 && [...document.images].every(x=>x.naturalWidth)")
        p.screenshot(path='studio.jpg',quality=88,full_page=True)
        b.close()
    print('STUDIO')
if __name__=='__main__':main()
